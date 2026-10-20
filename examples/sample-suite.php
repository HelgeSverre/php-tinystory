<?php

declare(strict_types=1);

use TinyStory\Console\Console;
use TinyStory\Support\Json;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Sampler;

require dirname(__DIR__).'/vendor/autoload.php';

$help = in_array($argv[1] ?? '', ['--help', '-h'], true);
if ($help || $argc < 2 || $argc > 4) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 examples/sample-suite.php CHECKPOINT_OR_RUN [TEMPERATURE] [continuations|free]\n");
    fwrite(STDERR, "Temperature defaults to 0.8; use 0 for greedy decoding.\n");
    fwrite(STDERR, "The default continuation suite generates up to 128 tokens; free stories use 256.\n");
    exit($help ? 0 : 2);
}

$temperature = filter_var($argv[2] ?? '0.8', FILTER_VALIDATE_FLOAT);
if ($temperature === false || ! is_finite($temperature) || $temperature < 0) {
    fwrite(STDERR, "Temperature must be a finite, non-negative number.\n");
    exit(2);
}

$suite = $argv[3] ?? 'continuations';
if (! in_array($suite, ['continuations', 'free'], true)) {
    fwrite(STDERR, "Suite must be continuations or free.\n");
    exit(2);
}

$path = Console::checkpoint($argv[1]);
[$model, , $tokenizer] = Checkpoint::load($path, BackendKind::Native->create(), withOptimizer: false);
// Preserve the original assessment protocol across inference optimizations.
$sampler = new Sampler($model, $tokenizer, cached: false);
$prompts = $suite === 'free'
    ? ['Once upon a time,', 'One day, a little rabbit']
    : Json::read(dirname(__DIR__).'/config/evaluation-prompts.json');
$maximum = $suite === 'free' ? 256 : 128;
$samples = [];
foreach ($prompts as $index => $prompt) {
    $seeds = $suite === 'free' ? [2000, 2001, 2002, 2003] : [1000 + $index];
    foreach ($seeds as $seed) {
        $samples[] = [
            'prompt' => $prompt,
            'seed' => $seed,
            'completion' => implode('', iterator_to_array($sampler->generate($prompt, maximum: $maximum, temperature: $temperature, topK: 40, seed: $seed))),
        ];
    }
}
echo json_encode([
    'checkpoint' => realpath($path),
    'weights_sha256' => hash_file('sha256', "$path/weights.f32"),
    'generation' => ['maximum' => $maximum, 'temperature' => $temperature, 'top_k' => 40],
    'samples' => $samples,
], JSON_PRETTY_PRINT | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR), "\n";
