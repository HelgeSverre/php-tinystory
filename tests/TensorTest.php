<?php

declare(strict_types=1);

use TinyStory\Tensor\BackendKind;

it('selects top-k rows with stable ties exclusions and bounded output', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    foreach ([1, 2, 17, 257, 4096] as $width) {
        $values = array_map(static fn (int $i): float => (($i * 37) % 101 - 50) / 8, range(0, 2 * $width - 1));
        $x = $b->fromArray($values, [2, $width]);
        foreach ([0, 1] as $row) {
            foreach ([null, $width > 1 ? 0 : null, $width > 1 ? $width - 1 : null] as $exclude) {
                $expected = array_slice($values, $row * $width, $width);
                if ($exclude !== null) {
                    unset($expected[$exclude]);
                }
                arsort($expected, SORT_NUMERIC);
                foreach ([1, 2, 40, $width + 1] as $k) {
                    expect($b->topK($x, $k, $row, $exclude))->toBe(array_slice($expected, 0, $k, preserve_keys: true));
                }
            }
        }
    }
    expect($b->topK($b->fromArray([0.0, -0.0, 0.0, -0.0], [1, 4]), 3))->toBe([0 => 0.0, 1 => -0.0, 2 => 0.0]);
})->with('backends');

it('rejects invalid top-k requests and nonfinite eligible scores', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $x = $b->zeros([2, 3]);
    foreach ([[0, 0, null], [1, -1, null], [1, 2, null], [1, 0, -1], [1, 0, 3]] as [$k, $row, $exclude]) {
        expect(fn () => $b->topK($x, $k, $row, $exclude))->toThrow(InvalidArgumentException::class);
    }
    expect(fn () => $b->topK($b->zeros([3]), 1))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->topK($b->zeros([1, 1]), 1, exclude: 0))->toThrow(InvalidArgumentException::class);
    $other = ($driver === 'php' ? BackendKind::Native : BackendKind::Php)->create();
    expect(fn () => $b->topK($other->zeros([1, 3]), 1))->toThrow(InvalidArgumentException::class);
    foreach ([NAN, INF, -INF] as $value) {
        $bad = $b->fromArray([2, $value, 1], [1, 3]);
        expect(fn () => $b->topK($bad, 1))->toThrow(RuntimeException::class);
        expect($b->topK($bad, 2, exclude: 1))->toBe([0 => 2.0, 2 => 1.0]);
    }
})->with('backends');

it('appends matrix rows without aliasing or rounding PHP doubles', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $first = $b->fromArray([1.0000000001, 2, 3, 4], [2, 2]);
    $second = $b->fromArray([5, 6], [1, 2]);
    $expected = [...$b->values($first), ...$b->values($second)];
    $joined = $b->appendRows($first, $second);
    expect($joined->shape)->toBe([3, 2])->and($b->values($joined))->toBe($expected);
    $joined->buffer[0] = 9.0;
    expect($first->buffer[0])->toBe($expected[0]);
    $second->buffer[0] = 8.0;
    expect($joined->buffer[4])->toBe(5.0);
    expect(fn () => $b->appendRows($first, $b->zeros([2, 3])))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->appendRows($first, $b->zeros([2])))->toThrow(InvalidArgumentException::class);
    $other = ($driver === 'php' ? BackendKind::Native : BackendKind::Php)->create();
    expect(fn () => $b->appendRows($first, $other->zeros([1, 2])))->toThrow(InvalidArgumentException::class);
})->with('backends');

it('multiplies rectangular matrices and accumulates parameter gradients', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $a = $b->fromArray([1, 2, 3, 4, 5, 6], [2, 3]);
    $w = $b->fromArray([1, 2, 3, 4, 5, 6], [3, 2]);
    $out = $b->matmul($a, $w);
    assertClose($b->values($out), [22, 28, 49, 64]);
    $b->matmul($a, $w, out: $out, beta: 1);
    assertClose($b->values($out), [44, 56, 98, 128]);
    assertClose($b->values($b->matmul($a, $a, transposeB: true)), [14, 32, 32, 77]);
    assertClose($b->values($b->matmul($a, $a, transposeA: true)), [17, 22, 27, 22, 29, 36, 27, 36, 45]);
})->with('backends');

it('handles batched attention and reversible head layouts', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $x = $b->fromArray(range(1, 24), [6, 4]);
    $heads = $b->heads($x, 2, 3, 2);
    expect($heads->shape)->toBe([4, 3, 2]);
    assertClose($b->values($heads), [1, 2, 5, 6, 9, 10, 3, 4, 7, 8, 11, 12, 13, 14, 17, 18, 21, 22, 15, 16, 19, 20, 23, 24]);
    assertClose($b->values($b->heads($heads, 2, 3, 2, reverse: true)), range(1, 24));
    $scores = $b->matmul($heads, $heads, transposeB: true);
    $p = $b->values($b->softmax($scores, causalLength: 3));
    for ($batch = 0; $batch < 4; $batch++) {
        for ($row = 0; $row < 3; $row++) {
            expect(array_sum(array_slice($p, $batch * 9 + $row * 3, 3)))->toEqualWithDelta(1, 1e-6);
            for ($col = $row + 1; $col < 3; $col++) {
                expect($p[$batch * 9 + $row * 3 + $col])->toBe(0.0);
            }
        }
    }
})->with('backends');

it('accumulates repeated embedding indices', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $table = $b->fromArray([1, 2, 3, 4, 5, 6], [3, 2]);
    assertClose($b->values($b->gather($table, [2, 0, 2])), [5, 6, 1, 2, 5, 6]);
    $grad = $b->zeros([3, 2]);
    $b->scatterAdd($b->fromArray([1, 2, 3, 4, 5, 6], [3, 2]), [2, 0, 2], $grad);
    assertClose($b->values($grad), [3, 4, 0, 0, 6, 8]);
})->with('backends');

it('computes stable loss on extreme logits and the exact softmax gradient', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    [$loss, $gradient] = $b->crossEntropy($b->fromArray([1000, 1000, -1000, -1000], [2, 2]), [0, 1]);
    expect($loss)->toEqualWithDelta(log(2), 1e-6);
    assertClose($b->values($gradient), [-0.25, 0.25, 0.25, -0.25]);
})->with('backends');

it('rejects invalid dimensions and indices before calling a kernel', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $x = $b->zeros([2, 3]);
    expect(fn () => $b->matmul($x, $x))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->gather($x, [-1]))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->gather($x, [2]))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->fromBytes('bad', [1]))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->zeros([0, 2]))->toThrow(InvalidArgumentException::class);
})->with('backends');

it('shares little-endian float32 serialization across drivers', function () {
    $native = BackendKind::Native->create();
    $php = BackendKind::Php->create();
    $x = $native->fromArray([1.25, -0.75, 1e-4], [3]);
    $loaded = $php->fromBytes($native->bytes($x), [3]);
    expect($php->bytes($loaded))->toBe($native->bytes($x));
});

it('matches GELU and its gradient across vector tails and saturated inputs', function () {
    $php = BackendKind::Php->create();
    $native = BackendKind::Native->create();
    foreach ([1, 3, 17, 257, 4099] as $count) {
        $values = array_map(static fn (int $i): float => ($i % 81 - 40) / 5, range(0, $count - 1));
        $upstream = array_map(static fn (int $i): float => ($i % 17 - 8) / 4, range(0, $count - 1));
        $px = $php->fromArray($values, [$count]);
        $nx = $native->fromArray($values, [$count]);
        assertClose($native->values($native->gelu($nx)), $php->values($php->gelu($px)), 2e-6);
        assertClose(
            $native->values($native->geluBackward($native->fromArray($upstream, [$count]), $nx)),
            $php->values($php->geluBackward($php->fromArray($upstream, [$count]), $px)),
            2e-6,
        );
    }
});

it('matches vectorized softmax loss and gradients across tails and extreme scores', function () {
    $php = BackendKind::Php->create();
    $native = BackendKind::Native->create();
    foreach ([1, 3, 31, 32, 33, 63, 257, 4099] as $width) {
        $values = array_map(static fn (int $i): float => 1000 + (($i * 37) % 101 - 50) / 4, range(0, 3 * $width - 1));
        $upstream = array_map(static fn (int $i): float => ($i % 13 - 6) / 4, range(0, 3 * $width - 1));
        $px = $php->fromArray($values, [3, $width]);
        $nx = $native->fromArray($values, [3, $width]);
        $pp = $php->softmax($px);
        $np = $native->softmax($nx);
        assertClose($native->values($np), $php->values($pp), 2e-6);
        assertClose($native->values($native->softmaxBackward($native->fromArray($upstream, [3, $width]), $np)),
            $php->values($php->softmaxBackward($php->fromArray($upstream, [3, $width]), $pp)), 2e-6);
        [$pl, $pg] = $php->crossEntropy($px, [0, $width - 1, intdiv($width, 2)]);
        [$nl, $ng] = $native->crossEntropy($nx, [0, $width - 1, intdiv($width, 2)]);
        expect($nl)->toEqualWithDelta($pl, 2e-6);
        assertClose($native->values($ng), $php->values($pg), 2e-6);
    }
    $values = array_fill(0, 33 * 33, -1000.0);
    $values[0] = 1000.0;
    assertClose($native->values($native->softmax($native->fromArray($values, [33, 33]), 33)),
        $php->values($php->softmax($php->fromArray($values, [33, 33]), 33)), 2e-6);
});

it('preserves double precision in SIMD normalization and squared norms', function () {
    $php = BackendKind::Php->create();
    $native = BackendKind::Native->create();
    foreach ([1, 3, 17, 33, 257] as $width) {
        $values = array_map(static fn (int $i): float => 1024 + ($i % 17 - 8) / 4, range(0, 3 * $width - 1));
        $nx = $native->fromArray($values, [3, $width]);
        $px = $php->fromBytes($native->bytes($nx), [3, $width]);
        $ng = $native->fromArray(array_fill(0, $width, 1), [$width]);
        $pg = $php->fromArray(array_fill(0, $width, 1), [$width]);
        [$no] = $native->norm($nx, $ng, $native->zeros([$width]));
        [$po] = $php->norm($px, $pg, $php->zeros([$width]));
        // Native stores the row mean/rstd as float32; PHP retains doubles.
        assertClose($native->values($no), $php->values($po), 6e-5);
        expect($native->squaredNorm($nx))->toEqualWithDelta($php->squaredNorm($px), 1e-6);
    }
    $values = [1e20, -1e20, 1e-20, -1e-20, 3.0];
    $nx = $native->fromArray($values, [5]);
    $px = $php->fromBytes($native->bytes($nx), [5]);
    expect($native->squaredNorm($nx) / $php->squaredNorm($px))->toEqualWithDelta(1.0, 1e-14);
});

it('excludes masked rows from both mean loss and every logit gradient', function (string $kind) {
    $b = BackendKind::from($kind)->create();
    $logits = $b->fromArray([1, 2, 3, 100, -100, 9, 3, 2, 1], [3, 3]);
    [$loss, $gradient] = $b->crossEntropy($logits, [2, -1, 0]);
    [$reference, $expected] = $b->crossEntropy($b->gather($logits, [0, 2]), [2, 0]);
    expect($loss)->toEqualWithDelta($reference, 1e-7);
    $values = $b->values($gradient);
    expect(array_slice($values, 3, 3))->toBe([0.0, 0.0, 0.0]);
    assertClose([...array_slice($values, 0, 3), ...array_slice($values, 6, 3)], $b->values($expected), 1e-7);
    expect(fn () => $b->crossEntropy($logits, [-1, -1, -1]))->toThrow(InvalidArgumentException::class);
    expect(fn () => $b->crossEntropy($logits, [-1, -2, 0]))->toThrow(InvalidArgumentException::class);
})->with(['php', 'native']);
