<?php

declare(strict_types=1);

use TinyStory\Console\Console;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Sampler;

require dirname(__DIR__).'/vendor/autoload.php';

if ($argc !== 2 || in_array($argv[1], ['--help', '-h'], true)) {
    fwrite(STDERR, "Usage: php85 -d ffi.enable=1 examples/sample-suite.php CHECKPOINT_OR_RUN\n");
    exit($argc === 2 ? 0 : 2);
}

$path = Console::checkpoint($argv[1]);
[$model, , $tokenizer] = Checkpoint::load($path, BackendKind::Native->create(), withOptimizer: false);
$sampler = new Sampler($model, $tokenizer);
$prompts = json_decode(file_get_contents(dirname(__DIR__).'/config/evaluation-prompts.json'), true, flags: JSON_THROW_ON_ERROR);
$samples = [];
foreach ($prompts as $index => $prompt) {
    $seed = 1000 + $index;
    $samples[] = [
        'prompt' => $prompt,
        'seed' => $seed,
        'completion' => implode('', iterator_to_array($sampler->generate($prompt, maximum: 128, temperature: 0.8, topK: 40, seed: $seed))),
    ];
}
echo json_encode([
    'checkpoint' => realpath($path),
    'weights_sha256' => hash_file('sha256', "$path/weights.f32"),
    'generation' => ['maximum' => 128, 'temperature' => 0.8, 'top_k' => 40],
    'samples' => $samples,
], JSON_PRETTY_PRINT | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR), "\n";
