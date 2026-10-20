<?php

declare(strict_types=1);

namespace TinyStory\Data;

use RuntimeException;
use SQLite3;

final class Prepare
{
    public static function run(string $raw, string $output, int $vocabulary = 4096, int $tokenizerStories = 20000, int $maximumStories = 0, ?\Closure $progress = null): array
    {
        if (! extension_loaded('sqlite3')) {
            throw new RuntimeException('Data preparation needs ext-sqlite3 for disk-backed deduplication.');
        }
        if ($tokenizerStories < 1 || $maximumStories < 0 || ($maximumStories > 0 && $tokenizerStories > $maximumStories)) {
            throw new RuntimeException('Tokenizer sample must be positive and fit inside the selected training corpus.');
        }
        if (is_dir($output)) {
            throw new RuntimeException("Output already exists: $output. Choose a new data directory to preserve reproducibility.");
        }
        foreach (Corpus::FILES as $source) {
            $path = "$raw/{$source['file']}";
            $progress?->__invoke("Verifying {$source['file']}");
            if (! is_file($path) || hash_file('sha256', $path) !== $source['sha256']) {
                throw new RuntimeException("Missing or unverified source file: $path");
            }
        }
        if (! mkdir($output, 0755, true)) {
            throw new RuntimeException("Cannot create $output");
        }
        $db = new SQLite3("$output/dedup.sqlite");
        $db->enableExceptions(true);
        $db->exec('CREATE TABLE stories (hash BLOB PRIMARY KEY, split TEXT NOT NULL) WITHOUT ROWID');
        $insert = $db->prepare('INSERT OR IGNORE INTO stories VALUES (:hash, :split)');
        $validationHashes = [];
        $validationPath = "$raw/".Corpus::FILES['validation']['file'];
        $trainPath = "$raw/".Corpus::FILES['train']['file'];
        foreach (Corpus::stories($validationPath) as $story) {
            $validationHashes[hash('sha256', $story)] = true;
        }
        $sample = (static function () use ($trainPath, $tokenizerStories, $validationHashes): \Generator {
            $seen = [];
            foreach (Corpus::stories($trainPath) as $story) {
                $hash = hash('sha256', $story);
                if (isset($validationHashes[$hash]) || isset($seen[$hash])) {
                    continue;
                }
                $seen[$hash] = true;
                yield $story;
                if (count($seen) >= $tokenizerStories) {
                    break;
                }
            }
        })();
        $progress?->__invoke('Training byte-fallback BPE on training stories only');
        $tokenizer = Tokenizer::train($sample, $vocabulary, $progress);
        if ($tokenizer->size !== $vocabulary) {
            throw new RuntimeException('Insufficient text to learn requested vocabulary.');
        }
        file_put_contents("$output/tokenizer.json", $tokenizer->json());
        $stats = [];
        // Reserve validation hashes first, excluding exact train/validation overlap.
        foreach (['validation' => $validationPath, 'train' => $trainPath] as $split => $path) {
            $stream = fopen("$output/$split.bin.part", 'wb');
            if ($stream === false) {
                throw new RuntimeException('Cannot create token stream.');
            }
            $stories = $tokens = $duplicates = 0;
            $db->exec('BEGIN');
            foreach (Corpus::stories($path) as $story) {
                $insert->bindValue(':hash', hash('sha256', $story, binary: true), SQLITE3_BLOB);
                $insert->bindValue(':split', $split, SQLITE3_TEXT);
                $insert->execute()->finalize();
                if ($db->changes() === 0) {
                    $duplicates++;

                    continue;
                }
                $ids = $tokenizer->encode($story, boundaries: true);
                $bytes = pack('v*', ...$ids);
                if (fwrite($stream, $bytes) !== strlen($bytes)) {
                    throw new RuntimeException('Short write preparing token stream.');
                }
                $tokens += count($ids);
                $stories++;
                if ($stories % 10000 === 0) {
                    $progress?->__invoke("$split: $stories stories, $tokens tokens");
                }
                if ($split === 'train' && $maximumStories > 0 && $stories >= $maximumStories) {
                    break;
                }
            }
            $db->exec('COMMIT');
            fclose($stream);
            rename("$output/$split.bin.part", "$output/$split.bin");
            $stats[$split] = compact('stories', 'tokens', 'duplicates') + ['sha256' => hash_file('sha256', "$output/$split.bin")];
        }
        $db->close();
        $manifest = [
            'format' => 'php-tinystory-data-v1',
            'source_revision' => Corpus::REVISION,
            'source_files' => Corpus::FILES,
            'license' => 'CDLA-Sharing-1.0',
            'tokenizer_sha256' => $tokenizer->hash(),
            'vocabulary' => $tokenizer->size,
            'tokenizer_training_stories_limit' => $tokenizerStories,
            'training_stories_limit' => $maximumStories,
            'token_format' => 'uint16 little endian, BOS and EOS around each story',
            'splits' => $stats,
        ];
        file_put_contents("$output/manifest.json", json_encode($manifest, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR)."\n");

        return $manifest;
    }
}
