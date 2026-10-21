<?php

declare(strict_types=1);

use TinyStory\Console\Console;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Sampler;

require dirname(__DIR__).'/vendor/autoload.php';

$help = in_array($argv[1] ?? '', ['--help', '-h'], true);
$driver = BackendKind::tryFrom($argv[2] ?? '');
$mode = $argv[3] ?? '';
$repetitions = filter_var($argv[4] ?? 1, FILTER_VALIDATE_INT);
if ($help || $argc < 4 || $argc > 5 || $driver === null || ! in_array($mode, ['full', 'cached'], true) || $repetitions === false || $repetitions < 1) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 examples/benchmark-generation.php CHECKPOINT_OR_RUN native|php full|cached [REPETITIONS]\n");
    fwrite(STDERR, "Times the same seeded cookie-story sample, excluding checkpoint loading. Pure PHP full-forward generation is slow.\n");
    exit($help ? 0 : 2);
}

$path = Console::checkpoint($argv[1]);
[$model, , $tokenizer] = Checkpoint::load($path, $driver->create(), withOptimizer: false);
$prompt = 'Sam and Ella found one cookie. They both wanted it, so';
$sampler = new Sampler($model, $tokenizer, cached: $mode === 'cached');
$measurements = [];
for ($repeat = 0; $repeat < $repetitions; $repeat++) {
    $start = hrtime(true);
    $pieces = iterator_to_array($sampler->generate($prompt, maximum: 128, temperature: 0.8, topK: 40, seed: 1004));
    $seconds = (hrtime(true) - $start) / 1e9;
    $completion = implode('', $pieces);
    $measurements[] = ['seconds' => $seconds, 'new_text_tokens' => count($pieces), 'tokens_per_second' => count($pieces) / $seconds];
}
echo json_encode([
    'checkpoint' => realpath($path),
    'weights_sha256' => hash_file('sha256', "$path/weights.f32"),
    'backend' => $driver->value,
    'mode' => $mode,
    'parameters' => $model->parameterCount,
    'generation' => ['maximum' => 128, 'temperature' => 0.8, 'top_k' => 40, 'seed' => 1004],
    'seconds' => $seconds,
    'measurements' => $measurements,
    'timing_scope' => 'Each generation includes prompt prefill and EOS decision; excludes checkpoint loading. Counts exclude prompt and EOS. No warmup is discarded.',
    'prompt' => $prompt,
    'completion' => $completion,
    'text_sha256' => hash('sha256', $prompt.$completion."\n"),
], JSON_PRETTY_PRINT | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR), "\n";
