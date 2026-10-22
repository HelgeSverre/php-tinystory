<?php

declare(strict_types=1);

namespace TinyStory\Data\Readers;

use Generator;
use RuntimeException;
use TinyStory\Data\Example;
use TinyStory\Support\Json;

final readonly class JsonLines implements Reader
{
    public function __construct(private string $completion = 'text', private ?string $prompt = null, private string $separator = "\n\n") {}

    public function read(string $path): Generator
    {
        $stream = fopen($path, 'rb');
        if ($stream === false) {
            throw new RuntimeException("Cannot open JSONL: $path");
        }
        try {
            while (($line = fgets($stream, 1_000_002)) !== false) {
                if (strlen($line) > 1_000_000) {
                    throw new RuntimeException('JSONL record exceeds 1 MB.');
                }
                if (trim($line) === '') {
                    continue;
                }
                $record = Json::decode($line);
                $answer = $record[$this->completion] ?? null;
                $request = $this->prompt === null ? '' : ($record[$this->prompt] ?? null);
                if (! is_string($answer) || ! is_string($request)) {
                    throw new RuntimeException('Configured JSONL fields must contain strings.');
                }
                yield new Example($answer, $request === '' ? '' : $request.$this->separator);
            }
        } finally {
            fclose($stream);
        }
    }
}
