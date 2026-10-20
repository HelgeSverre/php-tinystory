<?php

declare(strict_types=1);

namespace TinyStory\Training;

use InvalidArgumentException;

/** Small, explicitly checkpointable PRNG; no reliance on PHP's global random state. */
final class Random
{
    public function __construct(public private(set) int $state)
    {
        $this->state &= 0xFFFFFFFF;
        if ($this->state === 0) {
            $this->state = 1;
        }
    }

    public function next(): int
    {
        $x = $this->state;
        $x ^= ($x << 13) & 0xFFFFFFFF;
        $x ^= $x >> 17;
        $x ^= ($x << 5) & 0xFFFFFFFF;

        return $this->state = $x & 0xFFFFFFFF;
    }

    public function uniform(): float
    {
        return ($this->next() + 0.5) / 4294967296;
    }

    public function integer(int $exclusiveMaximum): int
    {
        if ($exclusiveMaximum < 1 || $exclusiveMaximum > 4294967296) {
            throw new InvalidArgumentException('Random bound must be in [1, 2^32].');
        }
        $limit = 4294967296 - (4294967296 % $exclusiveMaximum);
        do {
            $value = $this->next();
        } while ($value >= $limit);

        return $value % $exclusiveMaximum;
    }

    public function normal(): float
    {
        return sqrt(-2 * log($this->uniform())) * cos(2 * M_PI * $this->uniform());
    }
}
