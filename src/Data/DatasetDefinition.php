<?php

declare(strict_types=1);

namespace TinyStory\Data;

use InvalidArgumentException;
use TinyStory\Data\Readers\Csv;
use TinyStory\Data\Readers\DelimitedText;
use TinyStory\Data\Readers\JsonLines;
use TinyStory\Data\Readers\Reader;
use TinyStory\Data\Readers\TinyStoriesInstruct;
use TinyStory\Support\Json;

/** Versioned source manifest; adding another text/JSONL corpus needs only a JSON file. */
final readonly class DatasetDefinition
{
    public function __construct(public array $definition)
    {
        foreach (['name', 'revision', 'license', 'reader', 'files'] as $key) {
            if (! isset($definition[$key])) {
                throw new InvalidArgumentException("Dataset definition is missing $key.");
            }
        }
        foreach (['train', 'validation'] as $split) {
            $file = $definition['files'][$split] ?? [];
            if (! isset($file['file'], $file['sha256'], $file['bytes']) || basename($file['file']) !== $file['file']
                || ! preg_match('/^[a-f0-9]{64}$/D', $file['sha256']) || ! is_int($file['bytes']) || $file['bytes'] < 1) {
                throw new InvalidArgumentException("Invalid pinned source for $split.");
            }
        }
        $this->reader();
    }

    public static function load(string $nameOrPath = 'tinystories'): self
    {
        $path = is_file($nameOrPath) ? $nameOrPath : dirname(__DIR__, 2)."/config/datasets/$nameOrPath.json";

        return new self(Json::read($path));
    }

    public function reader(?string $split = null): Reader
    {
        $options = $this->definition['reader'];

        return match ($options['format'] ?? '') {
            'text' => new DelimitedText($options['delimiter'] ?? '<|endoftext|>'),
            'tinystories-instruct' => new TinyStoriesInstruct($split === null ? [] : ($this->definition['files'][$split]['exclude_records'] ?? [])),
            'jsonl' => new JsonLines($options['completion'] ?? 'text', $options['prompt'] ?? null, $options['separator'] ?? "\n\n"),
            'csv' => new Csv($options['completion'] ?? 'text', $options['prompt'] ?? null, $options['separator'] ?? "\n\n"),
            default => throw new InvalidArgumentException('Unknown dataset reader format.'),
        };
    }

    public function examples(string $raw, string $split): \Generator
    {
        yield from $this->reader($split)->read($raw.'/'.$this->definition['files'][$split]['file']);
    }
}
