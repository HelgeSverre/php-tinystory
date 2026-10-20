<?php

declare(strict_types=1);

namespace TinyStory\Training;

use RuntimeException;
use TinyStory\Model\Decoder;
use TinyStory\Tensor\Tensor;

final class AdamW
{
    public private(set) int $step = 0;

    /** @var array<string, array{Tensor, Tensor}> */
    public array $moments = [];

    public function __construct(public readonly Decoder $model) {}

    public function restoreStep(int $step): void
    {
        if ($step < 0) {
            throw new RuntimeException('Optimizer step cannot be negative.');
        }
        $this->step = $step;
    }

    public function update(float $learningRate, float $weightDecay = 0.1, float $clip = 1.0): float
    {
        if (! is_finite($learningRate) || $learningRate <= 0 || ! is_finite($weightDecay) || $weightDecay < 0 || ! is_finite($clip) || $clip <= 0) {
            throw new \InvalidArgumentException('Learning rate and clipping must be positive, and weight decay non-negative.');
        }
        $b = $this->model->backend;
        $squared = 0.0;
        foreach ($this->model->parameters as $name => $parameter) {
            if ($this->step > 0 && ! isset($this->moments[$name])) {
                throw new RuntimeException('Resuming training requires the complete optimizer state.');
            }
            $squared += $b->squaredNorm($parameter->gradient);
        }
        $norm = sqrt($squared);
        if (! is_finite($norm)) {
            throw new RuntimeException('Non-finite gradients; update was not applied.');
        }
        $scale = $norm > $clip ? $clip / ($norm + 1e-12) : 1.0;
        $this->step++;
        foreach ($this->model->parameters as $name => $parameter) {
            $this->moments[$name] ??= [$b->zeros($parameter->value->shape), $b->zeros($parameter->value->shape)];
            [$m, $v] = $this->moments[$name];
            $b->adam($parameter->value, $parameter->gradient, $m, $v, $learningRate, $this->step, $parameter->decay ? $weightDecay : 0.0, $scale);
        }

        return $norm;
    }
}
