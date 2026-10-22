<?php

declare(strict_types=1);

namespace TinyStory\Evaluation;

use TinyStory\Data\PreparedDataset;
use TinyStory\Support\Json;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Sampler;

final class InstructionEvaluation
{
    public function run(string $checkpoint, string $data, string $split = 'test', int $limit = 64, int $tokens = 192, float $temperature = 0.5, int $seed = 9000, BackendKind $backend = BackendKind::Native): array
    {
        if ($limit < 1 || $tokens < 1 || ! is_finite($temperature) || $temperature < 0) {
            throw new \InvalidArgumentException('Evaluation limits must be positive and temperature non-negative.');
        }
        $checkpoint = Checkpoint::resolve($checkpoint);
        [$model, , $tokenizer] = Checkpoint::load($checkpoint, $backend->create(), withOptimizer: false);
        $prepared = new PreparedDataset($data, $tokenizer);
        $metadata = $prepared->manifest['splits'][$split] ?? throw new \RuntimeException("No $split split.");
        $prepared->verify("$split.jsonl", $metadata['examples_sha256']);
        $examples = [];
        foreach (file("$data/$split.jsonl", FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES) as $line) {
            $example = Json::decode($line);
            if ($example['prompt'] === '') {
                throw new \RuntimeException('Instruction evaluation requires nonempty prompts.');
            }
            $examples[] = $example;
        }
        // Content hashes give a stable selection independent of the original source ordering.
        usort($examples, static fn ($a, $b) => strcmp($a['hash'], $b['hash']));
        $examples = array_slice($examples, 0, $limit);
        $sampler = new Sampler($model, $tokenizer);
        $samples = [];
        $wordHits = $wordCount = $allWordHits = $wordExamples = $sentenceHits = $sentenceExamples = 0;
        foreach ($examples as $index => $example) {
            $start = hrtime(true);
            $chunks = iterator_to_array($sampler->generate($example['prompt'], $tokens, $temperature, 40, $seed + $index));
            $seconds = (hrtime(true) - $start) / 1e9;
            $completion = implode('', $chunks);
            $checks = InstructionChecks::score($example['prompt'], $completion);
            $wordCount += count($checks['words']);
            $wordHits += count(array_filter($checks['words']));
            $wordExamples += (int) ($checks['all_words'] !== null);
            $allWordHits += (int) ($checks['all_words'] === true);
            $sentenceExamples += (int) ($checks['sentence_present'] !== null);
            $sentenceHits += (int) ($checks['sentence_present'] === true);
            $samples[] = $example + [
                'generated' => $completion, 'seed' => $seed + $index, 'new_tokens' => count($chunks),
                'seconds' => $seconds, 'tokens_per_second' => count($chunks) / $seconds,
                'reached_token_limit' => count($chunks) === $tokens, 'checks' => $checks,
            ];
        }

        return [
            'checkpoint' => realpath($checkpoint),
            'weights_sha256' => hash_file('sha256', "$checkpoint/weights.f32"),
            'dataset_manifest_sha256' => $prepared->hash,
            'split' => $split, 'selection' => 'ascending answer SHA-256',
            'backend' => $backend->value,
            'settings' => ['maximum_tokens' => $tokens, 'temperature' => $temperature, 'top_k' => 40, 'seed' => $seed],
            'summary' => [
                'examples' => count($samples),
                'required_words_found' => $wordHits, 'required_words_total' => $wordCount,
                'all_words_pass' => $allWordHits, 'all_words_examples' => $wordExamples,
                'required_sentence_pass' => $sentenceHits, 'required_sentence_examples' => $sentenceExamples,
                'reached_token_limit' => count(array_filter($samples, static fn ($s) => $s['reached_token_limit'])),
            ],
            'samples' => $samples,
        ];
    }
}
