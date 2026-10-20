<?php

declare(strict_types=1);

namespace TinyStory\Tensor;

use FFI\CData;
use InvalidArgumentException;

final class Tensor
{
    public int $size {
        get => array_product($this->shape);
    }

    /** @param list<int> $shape */
    public function __construct(
        public private(set) array $shape,
        public readonly BackendKind $kind,
        public array|CData $buffer,
    ) {
        self::validateShape($shape);
    }

    public static function validateShape(array $shape): void
    {
        if ($shape === [] || ! array_is_list($shape)) {
            throw new InvalidArgumentException('Tensor shape must be a nonempty list.');
        }
        foreach ($shape as $dimension) {
            if (! is_int($dimension) || $dimension < 1) {
                throw new InvalidArgumentException('Tensor dimensions must be positive integers.');
            }
        }
        if (array_product($shape) > 2_000_000_000) {
            throw new InvalidArgumentException('Tensor exceeds the supported 32-bit kernel index range.');
        }
    }
}
