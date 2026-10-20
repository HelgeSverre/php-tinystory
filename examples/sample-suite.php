<?php

declare(strict_types=1);

use TinyStory\Console\Console;
use TinyStory\Support\Json;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Sampler;

require dirname(__DIR__).'/vendor/autoload.php';

$help = in_array($argv[1] ?? '', ['--help', '-h'], true);
if ($help || $argc < 2 || $argc > 3) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 examples/sample-suite.php CHECKPOINT_OR_RUN [TEMPERATURE]\n");
    fwrite(STDERR, "Temperature defaults to 0.8; use 0 for greedy decoding.\n");
    exit($help ? 0 : 2);
}

$temperature = filter_var($argv[2] ?? '0.8', FILTER_VALIDATE_FLOAT);
if ($temperature === false || ! is_finite($temperature) || $temperature < 0) {
    fwrite(STDERR, "Temperature must be a finite, non-negative number.\n");
    exit(2);
}

$path = Console::checkpoint($argv[1]);
[$model, , $tokenizer] = Checkpoint::load($path, BackendKind::Native->create(), withOptimizer: false);
$sampler = new Sampler($model, $tokenizer);
$prompts = Json::read(dirname(__DIR__).'/config/evaluation-prompts.json');
$samples = [];
foreach ($prompts as $index => $prompt) {
    $seed = 1000 + $index;
    $samples[] = [
        'prompt' => $prompt,
        'seed' => $seed,
        'completion' => implode('', iterator_to_array($sampler->generate($prompt, maximum: 128, temperature: $temperature, topK: 40, seed: $seed))),
    ];
}
echo json_encode([
    'checkpoint' => realpath($path),
    'weights_sha256' => hash_file('sha256', "$path/weights.f32"),
    'generation' => ['maximum' => 128, 'temperature' => $temperature, 'top_k' => 40],
    'samples' => $samples,
], JSON_PRETTY_PRINT | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR), "\n";
