<?php

declare(strict_types=1);

namespace TinyStory\Model;

use InvalidArgumentException;
use NoDiscard;
use TinyStory\Support\Json;

final class ModelConfig
{
    public int $headWidth { get => intdiv($this->width, $this->heads); }

    public function __construct(
        public readonly int $vocabulary = 4096,
        public readonly int $context = 256,
        public readonly int $layers = 6,
        public readonly int $width = 256,
        public readonly int $heads = 4,
        public readonly int $hidden = 1024,
    ) {
        $this->validate();
    }

    public function validate(): void
    {
        foreach ($this->toArray() as $name => $value) {
            if ($value < 1) {
                throw new InvalidArgumentException("$name must be positive.");
            }
        }
        if ($this->width % $this->heads !== 0 || $this->vocabulary < 2) {
            throw new InvalidArgumentException('Width must divide evenly into heads, and vocabulary must contain at least two tokens.');
        }
    }

    public function toArray(): array
    {
        return [
            'vocabulary' => $this->vocabulary,
            'context' => $this->context,
            'layers' => $this->layers,
            'width' => $this->width,
            'heads' => $this->heads,
            'hidden' => $this->hidden,
        ];
    }

    #[NoDiscard]
    public function with(array $changes): self
    {
        $config = clone ($this, $changes);
        $config->validate();

        return $config;
    }

    #[NoDiscard]
    public static function fromArray(array $data): self
    {
        return new self(...($data['model'] ?? $data));
    }

    #[NoDiscard]
    public static function fromFile(string $path): self
    {
        return $path
            |> Json::read(...)
            |> self::fromArray(...);
    }
}
