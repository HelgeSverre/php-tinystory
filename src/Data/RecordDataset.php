<?php

declare(strict_types=1);

namespace TinyStory\Data;

use RuntimeException;
use TinyStory\Training\Random;

/** Each batch row contains one entire example; padding and optional prompt targets are ignored. */
final class RecordDataset implements BatchDataset
{
    private mixed $tokens = null;

    private readonly string $index;

    public int $records { get => intdiv(strlen($this->index), 16); }

    public function __construct(string $path, string $indexPath, public readonly int $context)
    {
        $this->index = file_get_contents($indexPath);
        if ($this->index === '' || strlen($this->index) % 16 !== 0 || ! is_file($path) || filesize($path) % 2 !== 0) {
            throw new RuntimeException('Malformed record token/index file.');
        }
        $offset = 0;
        for ($i = 0; $i < $this->records; $i++) {
            $entry = $this->entry($i);
            if ($entry['offset'] !== $offset || $entry['count'] < 2 || $entry['count'] > $context + 1
                || $entry['start'] < 1 || $entry['start'] >= $entry['count']) {
                throw new RuntimeException('Invalid record offsets, lengths, or supervision boundary.');
            }
            $offset += $entry['count'];
        }
        if ($offset * 2 !== filesize($path)) {
            throw new RuntimeException('Record index does not cover its token file.');
        }
        $this->tokens = fopen($path, 'rb');
        if ($this->tokens === false) {
            throw new RuntimeException("Cannot open $path");
        }
    }

    private function entry(int $index): array
    {
        return unpack('Poffset/Vcount/Vstart', $this->index, $index * 16);
    }

    public function batch(Random $random, int $batch, int $length): array
    {
        if ($batch < 1 || $length !== $this->context) {
            throw new RuntimeException('Record batches require a positive batch and the prepared context length.');
        }
        $inputs = $targets = [];
        for ($row = 0; $row < $batch; $row++) {
            $entry = $this->entry($random->integer($this->records));
            if (fseek($this->tokens, $entry['offset'] * 2) !== 0) {
                throw new RuntimeException('Cannot seek record token file.');
            }
            $bytes = fread($this->tokens, $entry['count'] * 2);
            if ($bytes === false || strlen($bytes) !== $entry['count'] * 2) {
                throw new RuntimeException('Short read from record token file.');
            }
            $ids = array_values(unpack('v*', $bytes));
            for ($position = 0; $position < $length; $position++) {
                $inputs[] = $ids[$position] ?? Tokenizer::EOS;
                $targets[] = $position + 1 >= $entry['start'] ? ($ids[$position + 1] ?? -1) : -1;
            }
        }

        return [$inputs, $targets];
    }

    public function __destruct()
    {
        if (is_resource($this->tokens)) {
            fclose($this->tokens);
        }
    }
}
