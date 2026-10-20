<?php

declare(strict_types=1);

namespace TinyStory\Data;

use Generator;
use RuntimeException;

final class Corpus
{
    public const string REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64';

    public const array FILES = [
        'train' => ['file' => 'TinyStoriesV2-GPT4-train.txt', 'sha256' => '6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443', 'bytes' => 2227753162],
        'validation' => ['file' => 'TinyStoriesV2-GPT4-valid.txt', 'sha256' => '6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d', 'bytes' => 22502601],
    ];

    public static function download(string $directory, ?\Closure $progress = null): void
    {
        if (! extension_loaded('curl')) {
            throw new RuntimeException('Corpus download requires ext-curl.');
        }
        if (! is_dir($directory) && ! mkdir($directory, 0755, true)) {
            throw new RuntimeException("Cannot create $directory");
        }
        foreach (self::FILES as $split => $source) {
            $path = "$directory/{$source['file']}";
            if (is_file($path) && hash_file('sha256', $path) === $source['sha256']) {
                $progress?->__invoke("$split already verified");

                continue;
            }
            $part = "$path.part";
            $stream = fopen($part, 'wb');
            if ($stream === false) {
                throw new RuntimeException("Cannot write $part");
            }
            $url = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/'.self::REVISION.'/'.$source['file'];
            $curl = curl_init($url);
            $lastReport = 0;
            curl_setopt_array($curl, [
                CURLOPT_FILE => $stream,
                CURLOPT_FOLLOWLOCATION => true,
                CURLOPT_FAILONERROR => true,
                CURLOPT_CONNECTTIMEOUT => 30,
                CURLOPT_LOW_SPEED_LIMIT => 1024,
                CURLOPT_LOW_SPEED_TIME => 120,
                CURLOPT_NOPROGRESS => false,
                CURLOPT_XFERINFOFUNCTION => static function ($handle, $total, $downloaded) use ($progress, $split, &$lastReport): int {
                    if (time() - $lastReport >= 10 && $downloaded > 0) {
                        $progress?->__invoke(sprintf('%s: %.1f MB downloaded', $split, $downloaded / 1e6));
                        $lastReport = time();
                    }

                    return 0;
                },
            ]);
            $ok = curl_exec($curl);
            $error = curl_error($curl);
            fclose($stream);
            if (! $ok) {
                throw new RuntimeException("Download failed: $error");
            }
            if (filesize($part) !== $source['bytes'] || hash_file('sha256', $part) !== $source['sha256']) {
                throw new RuntimeException("Downloaded $split failed its pinned size/SHA-256 check.");
            }
            if (! rename($part, $path)) {
                throw new RuntimeException("Cannot finish download to $path");
            }
            $progress?->__invoke("$split downloaded and verified");
        }
        file_put_contents("$directory/source.json", json_encode([
            'dataset' => 'roneneldan/TinyStories',
            'variant' => 'TinyStoriesV2-GPT4',
            'revision' => self::REVISION,
            'license' => 'CDLA-Sharing-1.0',
            'url' => 'https://huggingface.co/datasets/roneneldan/TinyStories',
            'files' => self::FILES,
        ], JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR)."\n");
    }

    /** @return Generator<int, string> */
    public static function stories(string $path, int $maximum = 0): Generator
    {
        $stream = fopen($path, 'rb');
        if ($stream === false) {
            throw new RuntimeException("Cannot open corpus: $path");
        }
        $story = '';
        $count = 0;
        try {
            while (($line = fgets($stream)) !== false) {
                $parts = explode('<|endoftext|>', $line);
                $story .= array_shift($parts);
                foreach ($parts as $part) {
                    $text = trim($story);
                    if ($text !== '') {
                        yield $text;
                        $count++;
                        if ($maximum > 0 && $count >= $maximum) {
                            return;
                        }
                    }
                    $story = $part;
                }
                if (strlen($story) > 1_000_000) {
                    throw new RuntimeException('Story exceeds 1 MB: expected TinyStories document delimiters.');
                }
            }
            if (trim($story) !== '') {
                yield trim($story);
            }
        } finally {
            fclose($stream);
        }
    }
}
