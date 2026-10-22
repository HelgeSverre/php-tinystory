<?php

declare(strict_types=1);

namespace TinyStory\Data\Preparation;

use RuntimeException;
use SQLite3;
use TinyStory\Data\Corpus;
use TinyStory\Data\DatasetDefinition;
use TinyStory\Data\Tokenizer;
use TinyStory\Support\Json;
use TinyStory\Training\Files;

final readonly class PrepareDataset
{
    public function __construct(private DatasetDefinition $dataset) {}

    public function run(string $raw, string $output, Options $options, ?\Closure $progress = null): array
    {
        if (file_exists($output)) {
            throw new RuntimeException("Output already exists: $output. Choose a new prepared dataset directory.");
        }
        (new Corpus($this->dataset))->verify($raw, $progress);
        $excluded = null;
        $excludedManifest = null;
        if ($options->excludeTrainingData !== null) {
            $excludedManifest = Json::read($options->excludeTrainingData.'/manifest.json');
            $excluded = new SQLite3($options->excludeTrainingData.'/dedup.sqlite', SQLITE3_OPEN_READONLY);
            $excluded->enableExceptions(true);
        }
        // Reserve all official validation answers before fitting the tokenizer or selecting train examples.
        $heldOut = [];
        foreach ($this->dataset->examples($raw, 'validation') as $example) {
            $heldOut[$example->hash] = true;
        }
        $sample = function () use ($raw, $heldOut, $options): \Generator {
            $seen = [];
            foreach ($this->dataset->examples($raw, 'train') as $example) {
                if (isset($heldOut[$example->hash]) || isset($seen[$example->hash])) {
                    continue;
                }
                $seen[$example->hash] = true;
                yield $example->text;
                if (count($seen) >= min($options->tokenizerRecords, $options->records ?: PHP_INT_MAX)) {
                    break;
                }
            }
        };
        $progress?->__invoke($options->tokenizer === null ? 'Fitting BPE on training examples only' : 'Reusing the checkpoint tokenizer');
        $tokenizer = $options->tokenizer === null
            ? Tokenizer::train($sample(), $options->vocabulary, $progress)
            : file_get_contents($options->tokenizer) |> Tokenizer::fromJson(...);
        if ($tokenizer->size !== $options->vocabulary) {
            throw new RuntimeException('Tokenizer vocabulary differs from requested vocabulary.');
        }
        if (! mkdir($output, 0755, true)) {
            throw new RuntimeException("Cannot create $output");
        }
        $db = new SQLite3("$output/dedup.sqlite");
        $db->enableExceptions(true);
        $db->exec('CREATE TABLE stories (hash BLOB PRIMARY KEY, split TEXT NOT NULL) WITHOUT ROWID');
        $insert = $db->prepare('INSERT OR IGNORE INTO stories VALUES (:hash, :split)');
        $priorTrain = $excluded?->prepare("SELECT 1 FROM stories WHERE hash = :hash AND split = 'train'");
        $splits = ['validation', ...($options->testFraction > 0 ? ['test'] : []), 'train'];
        $writers = [];
        $skipped = [];
        foreach ($splits as $split) {
            $writers[$split] = new WriteSplit($output, $split, $options->context !== null);
            $skipped[$split] = ['duplicates' => 0, 'over_context' => 0, 'pretraining_overlap' => 0];
        }
        Files::write("$output/tokenizer.json", $tokenizer->json());
        $db->exec('BEGIN');
        foreach (['validation', 'train'] as $sourceSplit) {
            foreach ($this->dataset->examples($raw, $sourceSplit) as $example) {
                $split = $sourceSplit;
                if ($sourceSplit === 'validation' && hexdec(substr($example->hash, 0, 8)) / 4294967296 < $options->testFraction) {
                    $split = 'test';
                }
                if ($sourceSplit === 'train' && isset($heldOut[$example->hash])) {
                    $skipped[$split]['duplicates']++;

                    continue;
                }
                if ($sourceSplit === 'validation' && $priorTrain !== null) {
                    $priorTrain->bindValue(':hash', hex2bin($example->hash), SQLITE3_BLOB);
                    $result = $priorTrain->execute();
                    $overlap = $result->fetchArray() !== false;
                    $result->finalize();
                    if ($overlap) {
                        $skipped[$split]['pretraining_overlap']++;

                        continue;
                    }
                }
                // Separate encoding prevents BPE merges from straddling the prompt/answer seam.
                $prompt = $tokenizer->encode($example->prompt);
                $ids = [Tokenizer::BOS, ...$prompt, ...$tokenizer->encode($example->completion), Tokenizer::EOS];
                if ($options->context !== null && count($ids) > $options->context + 1) {
                    $skipped[$split]['over_context']++;

                    continue;
                }
                $insert->bindValue(':hash', hex2bin($example->hash), SQLITE3_BLOB);
                $insert->bindValue(':split', $split, SQLITE3_TEXT);
                $insert->execute()->finalize();
                if ($db->changes() === 0) {
                    $skipped[$split]['duplicates']++;

                    continue;
                }
                $writers[$split]->append($example, $ids, 1 + count($prompt), $options->completionOnly);
                $count = $writers[$split]->records;
                if ($count % 5000 === 0) {
                    $progress?->__invoke("$split: $count examples");
                }
                if ($split === 'train' && $options->records > 0 && $count >= $options->records) {
                    break;
                }
            }
        }
        $db->exec('COMMIT');
        $db->close();
        $excluded?->close();
        $stats = [];
        foreach ($writers as $split => $writer) {
            $stats[$split] = $writer->finish() + $skipped[$split];
        }
        $manifest = [
            'format' => 'php-tinystory-data-v2',
            'source' => $this->dataset->definition,
            'tokenizer_sha256' => $tokenizer->hash(),
            'vocabulary' => $tokenizer->size,
            'sampling' => $options->context === null ? 'stream' : 'records',
            'context' => $options->context,
            'objective' => $options->completionOnly ? 'completion' : 'all',
            'options' => get_object_vars($options),
            'excluded_training_manifest_sha256' => $excludedManifest === null ? null : hash_file('sha256', $options->excludeTrainingData.'/manifest.json'),
            'excluded_training_index_sha256' => $excludedManifest === null ? null : hash_file('sha256', $options->excludeTrainingData.'/dedup.sqlite'),
            'token_format' => 'uint16 little endian, BOS and EOS per example',
            'index_format' => '16 bytes: uint64 LE token offset, uint32 LE token count, uint32 LE first supervised token',
            'splits' => $stats,
        ];
        Files::write("$output/manifest.json", json_encode($manifest, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR)."\n");

        return $manifest;
    }
}
