<?php

declare(strict_types=1);

namespace TinyStory\Tensor;

use FFI;
use FFI\CData;
use InvalidArgumentException;
use RuntimeException;

final class NativeBackend extends Backend
{
    public BackendKind $kind { get => BackendKind::Native; }

    private FFI $ffi;

    public function __construct(?string $library = null)
    {
        if (! extension_loaded('ffi')) {
            throw new RuntimeException('The native driver needs ext-ffi. Use --backend=php for the reference driver.');
        }
        if (pack('f', 1.0) !== pack('g', 1.0)) {
            throw new RuntimeException('The native checkpoint format currently requires a little-endian host.');
        }
        $root = dirname(__DIR__, 2);
        $extension = PHP_OS_FAMILY === 'Darwin' ? 'dylib' : 'so';
        $library ??= "$root/native/build/libtinystory.$extension";
        if (! is_file($library)) {
            throw new RuntimeException('Native library missing. Run `make native` first.');
        }
        $abi = FFI::cdef('int ts_abi_version(void);', $library);
        if ($abi->ts_abi_version() !== 2) {
            throw new RuntimeException('Native ABI mismatch. Rebuild with `make native`.');
        }
        $this->ffi = FFI::cdef(file_get_contents("$root/native/tensor.h"), $library);
    }

    protected function allocate(int $count): CData
    {
        return $this->ffi->new("float[$count]");
    }

    protected function copyBuffer(Tensor $source, Tensor $destination, int $offset): void
    {
        FFI::memcpy(FFI::addr($destination->buffer[$offset]), $source->buffer, $source->size * 4);
    }

    protected function selectTopK(Tensor $x, int $k, int $row, ?int $exclude): array
    {
        $width = $x->shape[1];
        $offset = $row * $width;
        $ids = $this->ffi->new("int[$k]");
        if ($this->ffi->ts_topk(FFI::addr($x->buffer[$offset]), $ids, $width, $k, $exclude ?? -1) < 0) {
            throw new RuntimeException('Top-k requires finite values.');
        }
        $values = [];
        for ($i = 0; $i < $k; $i++) {
            $column = $ids[$i];
            $values[$column] = (float) $x->buffer[$offset + $column];
        }

        return $values;
    }

    protected function kernel(string $name, mixed ...$arguments): mixed
    {
        $arguments = array_map(function (mixed $value): mixed {
            if ($value instanceof Tensor) {
                return $value->buffer;
            }
            if (is_array($value)) {
                $ids = $this->ffi->new('int['.count($value).']');
                foreach ($value as $i => $id) {
                    $ids[$i] = $id;
                }

                return $ids;
            }

            return $value;
        }, $arguments);

        return $this->ffi->{'ts_'.$name}(...$arguments);
    }

    public function bytes(Tensor $x): string
    {
        $this->check($x);

        return FFI::string($x->buffer, $x->size * 4);
    }

    public function fromBytes(string $bytes, array $shape): Tensor
    {
        if (strlen($bytes) !== array_product($shape) * 4) {
            throw new InvalidArgumentException('Float32 payload does not match tensor shape.');
        }
        $x = $this->zeros($shape);
        FFI::memcpy($x->buffer, $bytes, strlen($bytes));

        return $x;
    }
}
