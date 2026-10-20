<?php

declare(strict_types=1);

namespace TinyStory\Tensor;

enum BackendKind: string
{
    case Native = 'native';
    case Php = 'php';

    public function create(): Backend
    {
        return match ($this) {
            self::Native => new NativeBackend,
            self::Php => new PhpBackend,
        };
    }
}
