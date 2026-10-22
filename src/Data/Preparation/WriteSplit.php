<?php

declare(strict_types=1);

namespace TinyStory\Data\Preparation;

use TinyStory\Data\Example;

/** Writes token data and an optional fixed-width random-access record index. */
final class WriteSplit
{
    private mixed $tokens;

    private mixed $index;

    private mixed $examples;

    public private(set) int $records = 0;

    private int $count = 0;

    private int $supervised = 0;

    public function __construct(private readonly string $directory, private readonly string $split, private readonly bool $indexed)
    {
        $this->tokens = fopen("$directory/$split.bin", 'xb');
        $this->index = $indexed ? fopen("$directory/$split.idx", 'xb') : null;
        $this->examples = fopen("$directory/$split.jsonl", 'xb');
        if ($this->tokens === false || $this->index === false || $this->examples === false) {
            throw new \RuntimeException('Cannot create prepared split files.');
        }
    }

    public function append(Example $example, array $ids, int $promptLength, bool $completionOnly): void
    {
        $this->write($this->tokens, pack('v*', ...$ids));
        if ($this->indexed) {
            $this->write($this->index, pack('PVV', $this->count, count($ids), $completionOnly ? $promptLength : 1));
        }
        $this->write($this->examples, json_encode(['prompt' => $example->prompt, 'completion' => $example->completion, 'hash' => $example->hash], JSON_UNESCAPED_UNICODE | JSON_THROW_ON_ERROR)."\n");
        $this->records++;
        $this->count += count($ids);
        $this->supervised += count($ids) - ($completionOnly ? $promptLength : 1);
    }

    private function write(mixed $stream, string $bytes): void
    {
        if (fwrite($stream, $bytes) !== strlen($bytes)) {
            throw new \RuntimeException('Short write preparing dataset.');
        }
    }

    public function finish(): array
    {
        fclose($this->tokens);
        fclose($this->examples);
        if ($this->indexed) {
            fclose($this->index);
        }
        if ($this->records === 0) {
            throw new \RuntimeException("No eligible examples for $this->split; check context and exclusions.");
        }

        return [
            'records' => $this->records, 'tokens' => $this->count, 'supervised_tokens' => $this->supervised,
            'sha256' => hash_file('sha256', "$this->directory/$this->split.bin"),
            'examples_sha256' => hash_file('sha256', "$this->directory/$this->split.jsonl"),
            ...($this->indexed ? ['index_sha256' => hash_file('sha256', "$this->directory/$this->split.idx")] : []),
        ];
    }

    public function __destruct()
    {
        foreach ([$this->tokens, $this->index, $this->examples] as $stream) {
            if (is_resource($stream)) {
                fclose($stream);
            }
        }
    }
}
