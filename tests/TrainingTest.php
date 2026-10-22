<?php

declare(strict_types=1);

use Symfony\Component\Console\Tester\ApplicationTester;
use TinyStory\Application;
use TinyStory\Data\Preparation\Options;
use TinyStory\Data\Preparation\PrepareDataset;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Model\ModelConfig;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\AdamW;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Random;
use TinyStory\Training\Sampler;
use TinyStory\Training\StartTraining;
use TinyStory\Training\Trainer;
use TinyStory\Training\TrainingConfig;

function checkpointModel(): Decoder
{
    return new Decoder(new ModelConfig(vocabulary: 258, context: 4, layers: 1, width: 8, heads: 2, hidden: 12), BackendKind::Native->create());
}

function removeTestDirectory(string $path): void
{
    foreach (new RecursiveIteratorIterator(new RecursiveDirectoryIterator($path, FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::CHILD_FIRST) as $file) {
        $file->isDir() ? rmdir($file->getPathname()) : unlink($file->getPathname());
    }
    rmdir($path);
}

beforeEach(function () {
    $this->temporary = sys_get_temp_dir().'/tinystory-test-'.bin2hex(random_bytes(8));
    mkdir($this->temporary, 0755);
});

afterEach(function () {
    removeTestDirectory($this->temporary);
});

it('restores weights and optimizer moments for an identical next native update', function () {
    $model = checkpointModel();
    $optimizer = new AdamW($model);
    $tokenizer = Tokenizer::train(['A'], 258);
    $update = static function (Decoder $model, AdamW $optimizer): void {
        $model->zeroGradients();
        $model->loss([256, 65, 66, 65], [65, 66, 65, 257], 1, 4, backward: true);
        $optimizer->update(0.001);
    };
    $update($model, $optimizer);
    $path = "$this->temporary/checkpoint";
    Checkpoint::save($path, $model, $optimizer, $tokenizer, ['rng_state' => 123]);
    [, $inferenceOptimizer] = Checkpoint::load($path, BackendKind::Native->create(), withOptimizer: false);
    expect(fn () => $inferenceOptimizer->update(0.001))
        ->toThrow(RuntimeException::class, 'complete optimizer state');
    [$resumed, $restored, , $metadata] = Checkpoint::load($path, BackendKind::Native->create());
    expect($restored->step)->toBe(1)->and($metadata['rng_state'])->toBe(123);
    $update($model, $optimizer);
    $update($resumed, $restored);
    foreach ($model->parameters as $name => $parameter) {
        expect($model->backend->bytes($parameter->value))->toBe($resumed->backend->bytes($resumed->parameters[$name]->value));
        foreach ([0, 1] as $index) {
            expect($model->backend->bytes($optimizer->moments[$name][$index]))->toBe($resumed->backend->bytes($restored->moments[$name][$index]));
        }
    }
});

it('loads a native checkpoint in pure PHP and rejects corrupted tensor bytes', function () {
    $model = checkpointModel();
    $path = "$this->temporary/checkpoint";
    Checkpoint::save($path, $model, new AdamW($model), Tokenizer::train(['A'], 258), []);
    [$php] = Checkpoint::load($path, BackendKind::Php->create(), withOptimizer: false);
    expect($php->loss([256, 65, 66, 65], [65, 66, 65, 257], 1, 4))
        ->toEqualWithDelta($model->loss([256, 65, 66, 65], [65, 66, 65, 257], 1, 4), 1e-5);
    file_put_contents("$path/weights.f32", 'broken', FILE_APPEND);
    expect(fn () => Checkpoint::load($path, BackendKind::Native->create()))
        ->toThrow(RuntimeException::class, 'integrity check failed');
});

it('scales accumulated microbatch gradients like the combined batch', function () {
    $whole = checkpointModel();
    $micro = checkpointModel();
    $whole->loss([256, 65, 66, 65, 256, 67, 68, 67], [65, 66, 65, 257, 67, 68, 67, 257], 2, 4, backward: true);
    $micro->loss([256, 65, 66, 65], [65, 66, 65, 257], 1, 4, backward: true, gradientScale: 0.5);
    $micro->loss([256, 67, 68, 67], [67, 68, 67, 257], 1, 4, backward: true, gradientScale: 0.5);
    foreach ($whole->parameters as $name => $parameter) {
        assertClose($whole->backend->values($parameter->gradient), $micro->backend->values($micro->parameters[$name]->gradient), 1e-5);
    }
});

it('resumes the complete trainer deterministically and protects existing runs', function () {
    $data = "$this->temporary/data";
    mkdir($data);
    $tokenizer = Tokenizer::train(['A'], 258);
    $splits = [];
    foreach (['train', 'validation'] as $split) {
        // A deliberately tiny unit-test fixture, never part of the training corpus.
        file_put_contents("$data/$split.bin", pack('v*', ...$tokenizer->encode('A cat sat. A dog ran. A bird sang.', boundaries: true)));
        $splits[$split] = ['sha256' => hash_file('sha256', "$data/$split.bin")];
    }
    file_put_contents("$data/manifest.json", json_encode(['format' => 'php-tinystory-data-v1', 'tokenizer_sha256' => $tokenizer->hash(), 'splits' => $splits], JSON_THROW_ON_ERROR));
    $settings = new TrainingConfig(batch: 2, accumulation: 2, steps: 4, warmupSteps: 1, validateEvery: 4, validationBatches: 1, checkpointEvery: 4);
    $full = checkpointModel();
    expect(fn () => new Trainer($full, new AdamW($full), $tokenizer, $settings, new Random(42), $data, "$this->temporary/wrong-data", expectedManifestHash: 'different'))
        ->toThrow(RuntimeException::class, 'Resume dataset differs');
    $trainer = new Trainer($full, new AdamW($full), $tokenizer, $settings, new Random(42), $data, "$this->temporary/full");
    $trainer->run();
    unset($trainer);
    $model = checkpointModel();
    $optimizer = new AdamW($model);
    $run = "$this->temporary/split";
    $trainer = new Trainer($model, $optimizer, $tokenizer, $settings, new Random(42), $data, $run);
    expect(fn () => new Trainer($model, $optimizer, $tokenizer, $settings, new Random(42), $data, $run))
        ->toThrow(RuntimeException::class, 'Another trainer');
    $trainer->run(stopAfter: 2);
    unset($trainer);
    expect(fn () => new Trainer($model, $optimizer, $tokenizer, $settings, new Random(42), $data, $run))
        ->toThrow(RuntimeException::class, 'Existing run requires');
    $path = Checkpoint::resolve($run);
    [$model, $optimizer, $tokenizer, $saved] = Checkpoint::load($path, BackendKind::Native->create());
    $trainer = new Trainer($model, $optimizer, $tokenizer, TrainingConfig::fromArray($saved['settings']), new Random($saved['rng_state']), $data, $run, expectedManifestHash: $saved['data_manifest_sha256'], resumeFrom: $path);
    $trainer->run();
    unset($trainer);
    expect(hash_file('sha256', "$run/checkpoints/step-0000004/weights.f32"))
        ->toBe(hash_file('sha256', "$this->temporary/full/checkpoints/step-0000004/weights.f32"));
    expect(hash_file('sha256', "$run/checkpoints/step-0000004/optimizer.f32"))
        ->toBe(hash_file('sha256', "$this->temporary/full/checkpoints/step-0000004/optimizer.f32"));
    expect(fn () => new Trainer($model, $optimizer, $tokenizer, $settings, new Random(42), $data, $run, resumeFrom: $path))
        ->toThrow(RuntimeException::class, 'Existing run requires');
});

it('samples reproducibly and supports greedy generation', function () {
    $model = checkpointModel();
    $sampler = new Sampler($model, Tokenizer::train(['A'], 258));
    $first = iterator_to_array($sampler->generate('A', 12, seed: 37));
    expect(iterator_to_array($sampler->generate('A', 12, seed: 37)))->toBe($first);
    expect(iterator_to_array($sampler->generate('A', 12, temperature: 0.0, seed: 1)))
        ->toBe(iterator_to_array($sampler->generate('A', 12, temperature: 0.0, seed: 99)));
});

it('exposes the CLI and rejects an invalid backend before opening a run', function () {
    $application = new Application;
    $application->setAutoExit(false);
    $tester = new ApplicationTester($application);
    expect($tester->run(['command' => 'train', '--help' => true]))->toBe(0);
    expect($tester->getDisplay())->toContain('--stop-after', '--resume');
    expect($tester->run(['command' => 'train', 'run' => "$this->temporary/run", '--backend' => 'invalid']))->toBe(1);
    expect(is_dir("$this->temporary/run"))->toBeFalse();
});

it('weights unequal masked microbatches by supervised tokens', function () {
    $whole = checkpointModel();
    $micro = checkpointModel();
    $whole->loss([256, 65, 66, 65, 256, 67, 68, 67], [-1, 66, -1, 257, 67, 68, 67, 257], 2, 4, backward: true);
    $micro->loss([256, 65, 66, 65], [-1, 66, -1, 257], 1, 4, backward: true, gradientScale: 2 / 6);
    $micro->loss([256, 67, 68, 67], [67, 68, 67, 257], 1, 4, backward: true, gradientScale: 4 / 6);
    foreach ($whole->parameters as $name => $parameter) {
        assertClose($whole->backend->values($parameter->gradient), $micro->backend->values($micro->parameters[$name]->gradient), 1e-5);
    }
});

it('fine-tunes into a separate run and resumes masked record training exactly', function () {
    $raw = "$this->temporary/raw";
    mkdir($raw);
    $definition = fixtureDataset($raw, [['request' => 'Q', 'answer' => 'A'], ['request' => 'R', 'answer' => 'BB']], [['request' => 'S', 'answer' => 'C']]);
    $tokenizer = Tokenizer::train(['fixture'], 258);
    file_put_contents("$this->temporary/tokenizer.json", $tokenizer->json());
    $data = "$this->temporary/data";
    (new PrepareDataset($definition))->run($raw, $data, new Options(vocabulary: 258, tokenizer: "$this->temporary/tokenizer.json", context: 8, completionOnly: true));
    $model = new Decoder(new ModelConfig(vocabulary: 258, context: 8, layers: 1, width: 8, heads: 2, hidden: 12), BackendKind::Native->create());
    $optimizer = new AdamW($model);
    $model->loss([256, 65, 66, 65], [65, 66, 65, 257], 1, 4, backward: true);
    $optimizer->update(0.001);
    $parent = "$this->temporary/parent";
    Checkpoint::save($parent, $model, $optimizer, $tokenizer, []);
    $parentHash = hash_file('sha256', "$parent/weights.f32");
    $settings = new TrainingConfig(batch: 1, accumulation: 2, steps: 4, warmupSteps: 1, validateEvery: 4, validationBatches: 1, checkpointEvery: 4, samplePrompts: []);
    $config = "$this->temporary/config.json";
    file_put_contents($config, json_encode(['model' => $model->config->toArray(), 'training' => $settings->toArray()]));
    $start = new StartTraining;
    $full = $start("$this->temporary/full", $config, $data, BackendKind::Native, initialize: $parent);
    expect($full->optimizer->step)->toBe(0)->and($full->optimizer->moments)->toBe([]);
    $full->run();
    unset($full);
    $split = "$this->temporary/split";
    $trainer = $start($split, $config, $data, BackendKind::Native, initialize: $parent);
    $trainer->run(2);
    unset($trainer);
    $trainer = $start($split, $config, null, BackendKind::Native, resume: $split);
    $trainer->run();
    unset($trainer);
    $a = Checkpoint::resolve("$this->temporary/full");
    $b = Checkpoint::resolve($split);
    foreach (['weights.f32', 'optimizer.f32'] as $file) {
        expect(hash_file('sha256', "$a/$file"))->toBe(hash_file('sha256', "$b/$file"));
    }
    $saved = json_decode(file_get_contents("$b/checkpoint.json"), true)['training'];
    expect($saved['initialization']['weights_sha256'])->toBe($parentHash)
        ->and($saved['supervised_tokens_seen'])->toBeGreaterThan(0)
        ->and(hash_file('sha256', "$parent/weights.f32"))->toBe($parentHash);
    expect(fn () => $start("$this->temporary/invalid", $config, $data, BackendKind::Native, resume: $split, initialize: $parent))->toThrow(RuntimeException::class, 'cannot be combined');
});
