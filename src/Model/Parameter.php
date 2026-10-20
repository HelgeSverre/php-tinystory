<?php

declare(strict_types=1);

namespace TinyStory\Model;

use TinyStory\Tensor\Backend;
use TinyStory\Tensor\Tensor;

final readonly class Parameter
{
    public Tensor $gradient;

    public function __construct(
        public string $name,
        public Tensor $value,
        public bool $decay,
        Backend $backend,
    ) {
        $this->gradient = $backend->zeros($value->shape);
    }
}
