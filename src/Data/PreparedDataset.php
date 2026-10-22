<?php

declare(strict_types=1);

namespace TinyStory\Data;

use RuntimeException;
use TinyStory\Support\Json;

final readonly class PreparedDataset
{
    public array $manifest;

    public string $hash;

    public function __construct(public string $directory, Tokenizer $tokenizer)
    {
        $this->manifest = Json::read("$directory/manifest.json");
        $this->hash = hash_file('sha256', "$directory/manifest.json");
        if (! in_array($this->manifest['format'] ?? '', ['php-tinystory-data-v1', 'php-tinystory-data-v2'], true)
            || ($this->manifest['tokenizer_sha256'] ?? null) !== $tokenizer->hash()) {
            throw new RuntimeException('Dataset tokenizer fingerprint mismatch or unsupported format.');
        }
    }

    public function split(string $split, int $context): BatchDataset
    {
        $metadata = $this->manifest['splits'][$split] ?? throw new RuntimeException("Dataset has no $split split.");
        $this->verify("$split.bin", $metadata['sha256']);
        if (($this->manifest['sampling'] ?? 'stream') === 'records') {
            if ($this->manifest['context'] !== $context) {
                throw new RuntimeException('Prepared record context differs from model context.');
            }
            $this->verify("$split.idx", $metadata['index_sha256']);

            return new RecordDataset("$this->directory/$split.bin", "$this->directory/$split.idx", $context);
        }

        return new TokenDataset("$this->directory/$split.bin");
    }

    public function verify(string $file, string $hash): void
    {
        if (! is_file("$this->directory/$file") || hash_file('sha256', "$this->directory/$file") !== $hash) {
            throw new RuntimeException("Dataset integrity check failed: $file");
        }
    }
}
