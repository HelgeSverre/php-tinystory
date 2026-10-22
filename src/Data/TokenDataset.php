<?php

declare(strict_types=1);

namespace TinyStory\Data;

use RuntimeException;
use TinyStory\Training\Random;

/** Random-access uint16 little-endian token stream, kept on disk rather than in PHP arrays. */
final class TokenDataset implements BatchDataset
{
    private mixed $stream;

    public readonly int $tokens;

    public function __construct(public readonly string $path)
    {
        $bytes = is_file($path) ? filesize($path) : 0;
        if ($bytes < 4 || $bytes % 2 !== 0) {
            throw new RuntimeException("Missing or malformed token file: $path");
        }
        $this->stream = fopen($path, 'rb');
        if ($this->stream === false) {
            throw new RuntimeException("Cannot open token file: $path");
        }
        $this->tokens = intdiv($bytes, 2);
    }

    /** @return array{list<int>, list<int>} */
    public function batch(Random $random, int $batch, int $length): array
    {
        if ($batch < 1 || $length < 1 || $this->tokens <= $length) {
            throw new RuntimeException('Dataset must contain more tokens than the sequence length.');
        }
        $inputs = $targets = [];
        for ($i = 0; $i < $batch; $i++) {
            $offset = $random->integer($this->tokens - $length);
            if (fseek($this->stream, $offset * 2) !== 0) {
                throw new RuntimeException('Cannot seek token file.');
            }
            $bytes = fread($this->stream, ($length + 1) * 2);
            if (strlen($bytes) !== ($length + 1) * 2) {
                throw new RuntimeException('Short read from token file.');
            }
            $ids = array_values(unpack('v*', $bytes));
            array_push($inputs, ...array_slice($ids, 0, $length));
            array_push($targets, ...array_slice($ids, 1));
        }

        return [$inputs, $targets];
    }

    public function __destruct()
    {
        if (is_resource($this->stream)) {
            fclose($this->stream);
        }
    }
}
