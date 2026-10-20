<?php

declare(strict_types=1);

namespace TinyStory\Model;

use LogicException;
use TinyStory\Tensor\Tensor;

final class ForwardPass
{
    public function __construct(public readonly Tensor $logits, private ?array $tape) {}

    public function consumeTape(): array
    {
        $tape = $this->tape ?? throw new LogicException('This pass has no backward tape, or it was already consumed.');
        $this->tape = null;

        return $tape;
    }
}
