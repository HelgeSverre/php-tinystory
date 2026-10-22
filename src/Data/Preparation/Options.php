<?php

declare(strict_types=1);

namespace TinyStory\Data\Preparation;

final readonly class Options
{
    public function __construct(
        public int $vocabulary = 4096,
        public int $tokenizerRecords = 20000,
        public int $records = 200000,
        public ?string $tokenizer = null,
        public ?int $context = null,
        public bool $completionOnly = false,
        public float $testFraction = 0.0,
        public ?string $excludeTrainingData = null,
    ) {
        if ($vocabulary < 258 || $vocabulary > 65535 || $tokenizerRecords < 1 || $records < 0
            || ($context !== null && $context < 2) || ! is_finite($testFraction) || $testFraction < 0 || $testFraction >= 1
            || ($completionOnly && $context === null)) {
            throw new \InvalidArgumentException('Invalid preparation settings; completion-only training requires a record context.');
        }
    }
}
