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
if ($help || $argc !== 3) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-training-pair.php FIRST_LIBRARY SECOND_LIBRARY\n");
    fwrite(STDERR, "Libraries must implement the current ABI. Alternates full updates; never saves model weights.\n");
    exit($help ? 0 : 2);
}

$root = dirname(__DIR__);
$definition = Json::read("$root/config/stories.json");
$settings = TrainingConfig::fromArray($definition['training']);
$data = new TokenDataset("$root/data/stories-4096/train.bin");
$variants = [];
foreach (['first' => $argv[1], 'second' => $argv[2]] as $name => $library) {
    $model = new Decoder(ModelConfig::fromArray($definition), new NativeBackend($library));
    $variants[$name] = [$model, new AdamW($model), new Random($settings->seed)];
}
$measurements = [];
$order = ['first', 'second', ...array_merge(...array_fill(0, 3, ['first', 'second', 'second', 'first']))];
foreach ($order as $index => $name) {
    [$model, $optimizer, $random] = $variants[$name];
    $load = sys_getloadavg();
    $usage = getrusage();
    $start = hrtime(true);
    $model->zeroGradients();
    $loss = 0.0;
    for ($micro = 0; $micro < $settings->accumulation; $micro++) {
        [$x, $y] = $data->batch($random, $settings->batch, $model->config->context);
        $loss += $model->loss($x, $y, $settings->batch, $model->config->context, backward: true, gradientScale: 1 / $settings->accumulation);
    }
    $norm = $optimizer->update($settings->rate($optimizer->step + 1), $settings->weightDecay, $settings->clip);
    $seconds = (hrtime(true) - $start) / 1e9;
    $end = getrusage();
    $measurements[] = [
        'variant' => $name, 'warmup' => $index < 2, 'step' => $optimizer->step,
        'loss' => $loss / $settings->accumulation, 'gradient_norm' => $norm, 'seconds' => $seconds,
        'process_user_seconds' => $end['ru_utime.tv_sec'] - $usage['ru_utime.tv_sec'] + ($end['ru_utime.tv_usec'] - $usage['ru_utime.tv_usec']) / 1e6,
        'load_average_before' => $load,
    ];
    fwrite(STDERR, "$name step {$optimizer->step}: $seconds s\n");
}
echo json_encode([
    'first_library_sha256' => hash_file('sha256', $argv[1]),
    'second_library_sha256' => hash_file('sha256', $argv[2]),
    'model' => $model->config->toArray(), 'training' => $settings->toArray(),
    'tokens_per_update' => $settings->batch * $settings->accumulation * $model->config->context,
    'scope' => 'Two independent models, identical seeds/windows/schedules. One warmup each, then alternating ABBA updates. Both use the current PHP graph; libraries differ. No checkpoint loading or publication.',
    'measurements' => $measurements,
], JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR), "\n";
