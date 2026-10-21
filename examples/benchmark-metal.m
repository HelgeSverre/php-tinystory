/* Standalone feasibility probe, not a model backend. Build/run instructions in docs/performance.md. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#include <time.h>
#include <math.h>

static double seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static MPSMatrix *matrix(id<MTLDevice> device, int rows, int columns)
{
    MPSMatrixDescriptor *descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
        columns:columns rowBytes:columns * sizeof(float) dataType:MPSDataTypeFloat32];
    id<MTLBuffer> buffer = [device newBufferWithLength:rows * columns * sizeof(float)
        options:MTLResourceStorageModeShared];
    if (!buffer) { fprintf(stderr, "Metal allocation failed\n"); exit(1); }
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor];
}

int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) { fprintf(stderr, "Metal command queue unavailable\n"); return 1; }
        NSMutableArray *results = [NSMutableArray array];
        const int shapes[][4] = {{1, 256, 256, 0}, {1, 1024, 256, 0},
            {1, 4096, 256, 1}, {2048, 1024, 256, 0}, {2048, 4096, 256, 1}};
        for (size_t shape = 0; shape < sizeof(shapes) / sizeof(shapes[0]); ++shape) {
            int m = shapes[shape][0], n = shapes[shape][1], k = shapes[shape][2], tb = shapes[shape][3];
            MPSMatrix *a = matrix(device, m, k);
            MPSMatrix *b = matrix(device, tb ? n : k, tb ? k : n);
            MPSMatrix *c = matrix(device, m, n);
            float *av = a.data.contents, *bv = b.data.contents, *cv = c.data.contents;
            float *reference = calloc((size_t)m * n, sizeof(float));
            if (!reference) return 1;
            for (int i = 0; i < m * k; ++i) av[i] = (i % 31 - 15) / 32.0f;
            for (int i = 0; i < k * n; ++i) bv[i] = (i % 17 - 8) / 16.0f;
            MPSMatrixMultiplication *multiply = [[MPSMatrixMultiplication alloc] initWithDevice:device
                transposeLeft:NO transposeRight:tb resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:0];
            // Warm both paths. Buffers and compiled MPS kernels are reused throughout.
            cblas_sgemm(CblasRowMajor, CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                m, n, k, 1, av, k, bv, tb ? k : n, 0, reference, n);
            for (int warmup = 0; warmup < 3; ++warmup) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                [multiply encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
                [cb commit]; [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    fprintf(stderr, "%s\n", cb.error.description.UTF8String); return 1;
                }
            }
            double error = 0;
            for (int i = 0; i < m * n; ++i) {
                double delta = fabs((double)cv[i] - reference[i]);
                if (!isfinite(delta)) { fprintf(stderr, "Non-finite Metal result\n"); return 1; }
                error = fmax(error, delta);
            }
            if (!isfinite(error) || error > 1e-4) { fprintf(stderr, "Metal result mismatch\n"); return 1; }
            // Alternate CPU/GPU blocks to reduce temporal machine-load bias.
            NSMutableArray *cpuTimes = [NSMutableArray array], *gpuTimes = [NSMutableArray array];
            int repetitions = m == 1 ? 100 : 10;
            for (int round = 0; round < 6; ++round) {
                for (int order = 0; order < 2; ++order) {
                    BOOL gpu = (round + order) % 2;
                    double start = seconds();
                    for (int iteration = 0; iteration < repetitions; ++iteration) {
                        if (gpu) {
                            @autoreleasepool {
                                id<MTLCommandBuffer> cb = [queue commandBuffer];
                                [multiply encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
                                [cb commit]; [cb waitUntilCompleted];
                                if (cb.status == MTLCommandBufferStatusError) return 1;
                            }
                        } else {
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                                m, n, k, 1, av, k, bv, tb ? k : n, 0, reference, n);
                        }
                    }
                    [(gpu ? gpuTimes : cpuTimes) addObject:@((seconds() - start) / repetitions)];
                }
            }
            [results addObject:@{@"m":@(m), @"n":@(n), @"k":@(k), @"transpose_b":@(tb),
                @"max_absolute_error":@(error), @"accelerate_seconds_per_call":cpuTimes,
                @"metal_wait_seconds_per_call":gpuTimes}];
            free(reference);
        }
        NSDictionary *report = @{@"device":device.name, @"measurements":results,
            @"scope":@"Warm shared buffers, float32; synchronous encode/commit/wait per multiplication. No allocation, model graph, PHP or FFI timing. This probes the current synchronous primitive boundary, not a fully GPU-resident model."};
        NSData *json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];
        puts([[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding].UTF8String);
    }
    return 0;
}
