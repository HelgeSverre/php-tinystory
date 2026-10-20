<?php

declare(strict_types=1);

use TinyStory\Data\TokenDataset;
use TinyStory\Model\Decoder;
use TinyStory\Model\ModelConfig;
use TinyStory\Support\Json;
use TinyStory\Tensor\NativeBackend;
use TinyStory\Training\AdamW;
use TinyStory\Training\Random;
use TinyStory\Training\TrainingConfig;

require dirname(__DIR__).'/vendor/autoload.php';

$help = in_array($argv[1] ?? '', ['--help', '-h'], true);
if ($help || $argc < 2 || $argc > 3) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-step.php NATIVE_LIBRARY [MICROBATCH]\n");
    fwrite(STDERR, "An optional microbatch changes accumulation to preserve the effective batch.\n");
    exit($help ? 0 : 2);
}

$root = dirname(__DIR__);
$definition = Json::read("$root/config/stories.json");
$settings = TrainingConfig::fromArray($definition['training']);
if (isset($argv[2])) {
    $batch = filter_var($argv[2], FILTER_VALIDATE_INT);
    $windows = $settings->batch * $settings->accumulation;
    if ($batch === false || $batch < 1 || $windows % $batch !== 0) {
        fwrite(STDERR, "Microbatch must be a positive divisor of $windows.\n");
        exit(2);
    }
    $settings = TrainingConfig::fromArray([...$settings->toArray(), 'batch' => $batch, 'accumulation' => intdiv($windows, $batch)]);
}
$model = new Decoder(ModelConfig::fromArray($definition), new NativeBackend($argv[1]));
$optimizer = new AdamW($model);
$data = new TokenDataset("$root/data/stories-4096/train.bin");
$random = new Random($settings->seed);
$measurements = [];

// Five real-data updates from the same seed; setup and initialization are excluded.
for ($step = 1; $step <= 5; $step++) {
    $start = hrtime(true);
    $model->zeroGradients();
    $loss = 0.0;
    for ($micro = 0; $micro < $settings->accumulation; $micro++) {
        [$x, $y] = $data->batch($random, $settings->batch, $model->config->context);
        $loss += $model->loss($x, $y, $settings->batch, $model->config->context, backward: true, gradientScale: 1 / $settings->accumulation);
    }
    $norm = $optimizer->update($settings->rate($step), $settings->weightDecay, $settings->clip);
    $seconds = (hrtime(true) - $start) / 1e9;
    $tokens = $settings->batch * $settings->accumulation * $model->config->context;
    $measurements[] = ['step' => $step, 'loss' => $loss / $settings->accumulation, 'gradient_norm' => $norm, 'seconds' => $seconds, 'tokens_per_second' => $tokens / $seconds];
}

echo json_encode([
    'library_sha256' => hash_file('sha256', $argv[1]),
    'model' => $model->config->toArray(),
    'training' => $settings->toArray(),
    'peak_memory_mb' => memory_get_peak_usage(true) / 1e6,
    'measurements' => $measurements,
], JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR), "\n";
