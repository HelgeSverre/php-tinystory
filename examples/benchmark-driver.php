<?php

declare(strict_types=1);

use TinyStory\Console\Console;
use TinyStory\Data\TokenDataset;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Random;

require dirname(__DIR__).'/vendor/autoload.php';

if ($argc !== 3 || in_array($argv[1], ['--help', '-h'], true)) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-driver.php CHECKPOINT_OR_RUN native|php\n");
    fwrite(STDERR, "Use a small checkpoint: this measures three updates with batch 1 and at most 16 tokens.\n");
    exit($argc === 2 && in_array($argv[1], ['--help', '-h'], true) ? 0 : 2);
}

$kind = BackendKind::tryFrom($argv[2]);
if ($kind === null) {
    fwrite(STDERR, "Backend must be native or php.\n");
    exit(2);
}

$path = Console::checkpoint($argv[1]);
[$model, $optimizer, , $training] = Checkpoint::load($path, $kind->create());
$data = new TokenDataset($training['data_directory'].'/train.bin');
$random = new Random(20261020);
$length = min(16, $model->config->context);
$initialStep = $optimizer->step;
$measurements = [];
$windows = hash_init('sha256');

// Checkpoint loading is excluded; each timed update includes data access,
// gradient clearing, forward/backward, clipping, and AdamW. Nothing is saved.
for ($step = 1; $step <= 3; $step++) {
    $start = hrtime(true);
    [$x, $y] = $data->batch($random, 1, $length);
    $model->zeroGradients();
    $loss = $model->loss($x, $y, 1, $length, backward: true);
    $norm = $optimizer->update(0.0001);
    $seconds = (hrtime(true) - $start) / 1e9;
    $measurements[] = ['update' => $step, 'loss' => $loss, 'gradient_norm' => $norm, 'seconds' => $seconds, 'tokens_per_second' => $length / $seconds];
    hash_update($windows, pack('v*', ...$x, ...$y));
}

echo json_encode([
    'backend' => $kind->value,
    'php_version' => PHP_VERSION,
    'os' => PHP_OS_FAMILY,
    'model' => $model->config->toArray(),
    'parameters' => $model->parameterCount,
    'initial_optimizer_step' => $initialStep,
    'weights_sha256' => hash_file('sha256', "$path/weights.f32"),
    'optimizer_sha256' => hash_file('sha256', "$path/optimizer.f32"),
    'sampled_windows_sha256' => hash_final($windows),
    'batch' => 1,
    'sequence_length' => $length,
    'learning_rate' => 0.0001,
    'measurements' => $measurements,
], JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR), "\n";
