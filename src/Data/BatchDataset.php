<?php

declare(strict_types=1);

namespace TinyStory\Data;

use TinyStory\Training\Random;

interface BatchDataset
{
    /** @return array{list<int>, list<int>} Inputs and shifted targets; -1 excludes a target from loss. */
    public function batch(Random $random, int $batch, int $length): array;
}
