<?php

declare(strict_types=1);

namespace TinyStory\Training;

use InvalidArgumentException;

final readonly class TrainingConfig
{
    public function __construct(
        public int $batch = 8,
        public int $accumulation = 8,
        public int $steps = 6104,
        public float $learningRate = 0.0005,
        public int $warmupSteps = 100,
        public float $weightDecay = 0.1,
        public float $clip = 1.0,
        public int $seed = 42,
        public int $validateEvery = 100,
        public int $validationBatches = 8,
        public int $checkpointEvery = 500,
        public array $samplePrompts = [
            'Lily found a small red box under the tree. Inside the box',
            'Tom wanted to help his friend fix the broken toy. First, he',
        ],
    ) {
        if (min($batch, $accumulation, $steps, $validateEvery, $validationBatches, $checkpointEvery) < 1 || $warmupSteps < 0 || ! is_finite($learningRate) || $learningRate <= 0 || ! is_finite($weightDecay) || $weightDecay < 0 || ! is_finite($clip) || $clip <= 0) {
            throw new InvalidArgumentException('Invalid training settings: counts and rates must be positive.');
        }
        foreach ($samplePrompts as $prompt) {
            if (! is_string($prompt)) {
                throw new InvalidArgumentException('Sample prompts must be strings.');
            }
        }
    }

    public static function fromArray(array $data): self
    {
        $map = ['learning_rate' => 'learningRate', 'warmup_steps' => 'warmupSteps', 'weight_decay' => 'weightDecay', 'validate_every' => 'validateEvery', 'validation_batches' => 'validationBatches', 'checkpoint_every' => 'checkpointEvery', 'sample_prompts' => 'samplePrompts'];
        $arguments = [];
        foreach ($data as $key => $value) {
            $arguments[$map[$key] ?? $key] = $value;
        }

        return new self(...$arguments);
    }

    public function rate(int $step): float
    {
        if ($step <= $this->warmupSteps) {
            return $this->learningRate * $step / max(1, $this->warmupSteps);
        }
        $progress = min(1.0, ($step - $this->warmupSteps) / max(1, $this->steps - $this->warmupSteps));

        return $this->learningRate * (0.1 + 0.9 * 0.5 * (1 + cos(M_PI * $progress)));
    }

    public function toArray(): array
    {
        return get_object_vars($this);
    }
}
