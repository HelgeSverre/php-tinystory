<?php

declare(strict_types=1);

namespace TinyStory\Data;

use RuntimeException;
use TinyStory\Training\Files;

/** Source-file acquisition and integrity, independent of record parsing. */
final readonly class Corpus
{
    public function __construct(public DatasetDefinition $dataset) {}

    public function download(string $directory, ?\Closure $progress = null): void
    {
        if (! extension_loaded('curl')) {
            throw new RuntimeException('Corpus download requires ext-curl.');
        }
        if (! is_dir($directory) && ! mkdir($directory, 0755, true)) {
            throw new RuntimeException("Cannot create $directory");
        }
        foreach ($this->dataset->definition['files'] as $split => $source) {
            $path = "$directory/{$source['file']}";
            if ($this->matches($path, $source)) {
                $progress?->__invoke("$split already verified");

                continue;
            }
            $part = "$path.part";
            if (! $this->matches($part, $source)) {
                $url = $source['url'] ?? 'https://huggingface.co/datasets/'.$this->dataset->definition['name'].'/resolve/'.$this->dataset->definition['revision'].'/'.$source['file'];
                $this->fetch($url, $part, $split, $progress);
            }
            if (! $this->matches($part, $source)) {
                throw new RuntimeException("Downloaded $split failed its pinned size/SHA-256 check.");
            }
            if (! rename($part, $path)) {
                throw new RuntimeException("Cannot finish download to $path");
            }
            $progress?->__invoke("$split downloaded and verified");
        }
        Files::write("$directory/source.json", json_encode($this->dataset->definition, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR)."\n");
    }

    private function matches(string $path, array $source): bool
    {
        clearstatcache(true, $path);

        return is_file($path) && filesize($path) === $source['bytes'] && hash_file('sha256', $path) === $source['sha256'];
    }

    private function fetch(string $url, string $path, string $split, ?\Closure $progress): void
    {
        $stream = fopen($path, 'wb');
        if ($stream === false) {
            throw new RuntimeException("Cannot write $path");
        }
        $curl = curl_init($url);
        $lastReport = 0;
        curl_setopt_array($curl, [
            CURLOPT_FILE => $stream, CURLOPT_FOLLOWLOCATION => true, CURLOPT_FAILONERROR => true,
            CURLOPT_PROTOCOLS => CURLPROTO_HTTPS, CURLOPT_REDIR_PROTOCOLS => CURLPROTO_HTTPS,
            CURLOPT_CONNECTTIMEOUT => 30, CURLOPT_LOW_SPEED_LIMIT => 1024, CURLOPT_LOW_SPEED_TIME => 120,
            CURLOPT_NOPROGRESS => false,
            CURLOPT_XFERINFOFUNCTION => static function ($handle, $total, $downloaded) use ($progress, $split, &$lastReport): int {
                if (time() - $lastReport >= 10 && $downloaded > 0) {
                    $progress?->__invoke(sprintf('%s: %.1f MB downloaded', $split, $downloaded / 1e6));
                    $lastReport = time();
                }

                return 0;
            },
        ]);
        try {
            if (! curl_exec($curl)) {
                throw new RuntimeException('Download failed: '.curl_error($curl));
            }
        } finally {
            fclose($stream);
        }
    }

    public function verify(string $directory, ?\Closure $progress = null): void
    {
        foreach ($this->dataset->definition['files'] as $source) {
            $path = "$directory/{$source['file']}";
            $progress?->__invoke("Verifying {$source['file']}");
            if (! $this->matches($path, $source)) {
                throw new RuntimeException("Missing or unverified source file: $path");
            }
        }
    }
}
