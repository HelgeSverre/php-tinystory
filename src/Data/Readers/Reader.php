<?php

declare(strict_types=1);

namespace TinyStory\Data\Readers;

use TinyStory\Data\Example;

interface Reader
{
    /** @return \Generator<int, Example> */
    public function read(string $path): \Generator;
}
