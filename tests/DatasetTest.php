<?php

declare(strict_types=1);

use TinyStory\Data\DatasetDefinition;
use TinyStory\Data\Preparation\Options;
use TinyStory\Data\Preparation\PrepareDataset;
use TinyStory\Data\PreparedDataset;
use TinyStory\Data\Readers\Csv;
use TinyStory\Data\Readers\TinyStoriesInstruct;
use TinyStory\Data\Tokenizer;
use TinyStory\Training\Random;

beforeEach(function () {
    $this->temporary = sys_get_temp_dir().'/tinystory-dataset-'.bin2hex(random_bytes(8));
    mkdir($this->temporary, 0755);
});
afterEach(function () {
    removeTestDirectory($this->temporary);
});

function fixtureDataset(string $directory, array $train, array $validation): DatasetDefinition
{
    $files = [];
    foreach (['train' => $train, 'validation' => $validation] as $split => $examples) {
        $path = "$directory/$split.jsonl";
        file_put_contents($path, implode("\n", array_map(json_encode(...), $examples))."\n");
        $files[$split] = ['file' => "$split.jsonl", 'bytes' => filesize($path), 'sha256' => hash_file('sha256', $path)];
    }

    return new DatasetDefinition(['name' => 'test/fixture', 'revision' => 'unit-test', 'license' => 'test-only', 'reader' => ['format' => 'jsonl', 'prompt' => 'request', 'completion' => 'answer', 'separator' => "\n"], 'files' => $files]);
}

it('reads actual instruction boundaries while retaining the complete brief', function () {
    $path = "$this->temporary/source.txt";
    file_put_contents($path, "Words: cat, blue, toy\nStory:\nA cat has a blue toy.\n<|endoftext|>\nFeatures: Dialogue\nStory: A bird said hi.");
    $examples = iterator_to_array((new TinyStoriesInstruct)->read($path), false);
    expect($examples[0]->prompt)->toBe("Words: cat, blue, toy\nStory:\n")
        ->and($examples[0]->completion)->toBe('A cat has a blue toy.')
        ->and($examples[1]->completion)->toBe('A bird said hi.');
    file_put_contents($path, 'An unlabelled story.');
    expect(fn () => iterator_to_array((new TinyStoriesInstruct)->read($path)))->toThrow(RuntimeException::class, 'separator');
});

it('deduplicates by answer across prompts and splits and masks only prompt and padding targets', function () {
    $dataset = fixtureDataset($this->temporary,
        [['request' => 'Say', 'answer' => 'OK'], ['request' => 'Repeat', 'answer' => 'OK'], ['request' => 'Leak', 'answer' => 'NO']],
        [['request' => 'Ask', 'answer' => 'NO']]);
    $tokenizer = Tokenizer::train(['fixture'], 258);
    file_put_contents("$this->temporary/tokenizer.json", $tokenizer->json());
    $out = "$this->temporary/prepared";
    $options = new Options(vocabulary: 258, records: 0, tokenizer: "$this->temporary/tokenizer.json", context: 16, completionOnly: true);
    $manifest = (new PrepareDataset($dataset))->run($this->temporary, $out, $options);
    expect($manifest['splits']['train']['records'])->toBe(1)
        ->and($manifest['splits']['train']['duplicates'])->toBe(2);
    $prepared = new PreparedDataset($out, $tokenizer);
    $train = $prepared->split('train', 16);
    [$x, $y] = $train->batch(new Random(1), 1, 16);
    expect($train->batch(new Random(1), 1, 16))->toBe([$x, $y]);
    expect($x[0])->toBe(Tokenizer::BOS);
    expect(array_values(array_filter($y, fn ($id) => $id !== -1)))->toBe([ord('O'), ord('K'), Tokenizer::EOS]);
    expect(array_slice($y, 0, 4))->toBe([-1, -1, -1, -1]);
    expect($y[6])->toBe(Tokenizer::EOS)->and($y[7])->toBe(-1);
    expect(fn () => (new PrepareDataset($dataset))->run($this->temporary, $out, $options))->toThrow(RuntimeException::class, 'already exists');
    expect(fn () => $prepared->split('train', 8))->toThrow(RuntimeException::class, 'context');
    file_put_contents("$out/train.idx", 'bad', FILE_APPEND);
    expect(fn () => $prepared->split('train', 16))->toThrow(RuntimeException::class, 'integrity');
});

it('separates test answers reproducibly and excludes exact pretraining overlap', function () {
    $validation = [];
    for ($i = 0; $i < 30; $i++) {
        $validation[] = ['request' => 'Ask', 'answer' => "Answer $i"];
    }
    $dataset = fixtureDataset($this->temporary, [['request' => 'Train', 'answer' => 'Different answer']], $validation);
    $tokenizer = Tokenizer::train(['fixture'], 258);
    file_put_contents("$this->temporary/tokenizer.json", $tokenizer->json());
    $prior = "$this->temporary/prior";
    mkdir($prior);
    file_put_contents("$prior/manifest.json", '{}');
    $db = new SQLite3("$prior/dedup.sqlite");
    $db->exec('CREATE TABLE stories (hash BLOB PRIMARY KEY, split TEXT)');
    $statement = $db->prepare('INSERT INTO stories VALUES (:hash, :split)');
    $statement->bindValue(':hash', hash('sha256', 'Answer 0', true), SQLITE3_BLOB);
    $statement->bindValue(':split', 'train', SQLITE3_TEXT);
    $statement->execute()->finalize();
    $db->close();
    $options = new Options(vocabulary: 258, records: 0, tokenizer: "$this->temporary/tokenizer.json", context: 64, testFraction: 0.5, excludeTrainingData: $prior);
    $a = (new PrepareDataset($dataset))->run($this->temporary, "$this->temporary/a", $options);
    $b = (new PrepareDataset($dataset))->run($this->temporary, "$this->temporary/b", $options);
    expect($a)->toBe($b);
    expect($a['splits']['validation']['records'] + $a['splits']['test']['records'])->toBe(29);
    expect($a['splits']['validation']['pretraining_overlap'] + $a['splits']['test']['pretraining_overlap'])->toBe(1);
    $read = fn ($path) => array_column(array_map(fn ($line) => json_decode($line, true), file($path)), 'hash');
    expect(array_intersect($read("$this->temporary/a/validation.jsonl"), $read("$this->temporary/a/test.jsonl")))->toBe([]);
});

it('rejects unverified source bytes and filters overlength examples without truncation', function () {
    $dataset = fixtureDataset($this->temporary, [['request' => 'Q', 'answer' => 'YES'], ['request' => 'Q', 'answer' => str_repeat('x', 100)]], [['request' => 'Q', 'answer' => 'NO']]);
    $tokenizer = Tokenizer::train(['fixture'], 258);
    file_put_contents("$this->temporary/tokenizer.json", $tokenizer->json());
    $options = new Options(vocabulary: 258, records: 0, tokenizer: "$this->temporary/tokenizer.json", context: 8, completionOnly: true);
    $manifest = (new PrepareDataset($dataset))->run($this->temporary, "$this->temporary/prepared", $options);
    expect($manifest['splits']['train']['over_context'])->toBe(1);
    file_put_contents("$this->temporary/train.jsonl", 'corrupt', FILE_APPEND);
    expect(fn () => (new PrepareDataset($dataset))->run($this->temporary, "$this->temporary/fail", $options))->toThrow(RuntimeException::class, 'unverified');
});

it('moves trailing summary metadata into the brief without contaminating the story answer', function () {
    $path = "$this->temporary/source.txt";
    file_put_contents($path, "Story: A bird sang.\nSummary: A singing bird.\nWords: bird, sang\n<|endoftext|>\nbroken fragment");
    $examples = iterator_to_array((new TinyStoriesInstruct(excludeRecords: [1]))->read($path), false);
    expect(count($examples))->toBe(1)
        ->and($examples[0]->prompt)->toBe("Summary: A singing bird.\nWords: bird, sang\nStory:\n")
        ->and($examples[0]->completion)->toBe('A bird sang.')
        ->and($examples[0]->hash)->toBe(hash('sha256', 'A bird sang.'));
});

it('maps CSV columns while preserving quoted commas and multiline answers', function () {
    $path = "$this->temporary/source.csv";
    $stream = fopen($path, 'wb');
    fputcsv($stream, ['request', 'answer'], escape: '');
    fputcsv($stream, ['Say hello, please', "Hello!\nWelcome."], escape: '');
    fclose($stream);
    $examples = iterator_to_array((new Csv('answer', 'request', "\nReply:\n"))->read($path), false);
    expect($examples[0]->prompt)->toBe("Say hello, please\nReply:\n")
        ->and($examples[0]->completion)->toBe("Hello!\nWelcome.");
});
