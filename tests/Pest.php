<?php

declare(strict_types=1);

function assertClose(array $actual, array $expected, float $tolerance = 2e-5): void
{
    expect(count($actual))->toBe(count($expected));
    foreach ($expected as $i => $value) {
        expect($actual[$i])->toEqualWithDelta($value, $tolerance, "Mismatch at element $i");
    }
}

dataset('backends', ['php', 'native']);
