<?php

declare(strict_types=1);

namespace TinyStory\Training;

use RuntimeException;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Model\ModelConfig;
use TinyStory\Support\Json;
use TinyStory\Tensor\BackendKind;

/** Fresh training, exact resume, and weight-only fine-tuning are deliberately distinct operations. */
final class StartTraining
{
    public function __invoke(
        string $run,
        string $config,
        ?string $data,
        BackendKind $backend,
        ?string $resume = null,
        ?string $initialize = null,
        ?int $steps = null,
        ?\Closure $report = null,
    ): Trainer {
        if (($resume !== null && $initialize !== null) || ($resume !== null && $steps !== null)) {
            throw new RuntimeException('Resume preserves the schedule and cannot be combined with --initialize or --steps.');
        }
        if ($steps !== null && $steps < 1) {
            throw new RuntimeException('steps must be positive.');
        }
        $driver = $backend->create();
        $expectedHash = null;
        $initialization = [];
        $supervisedTokens = 0;
        if ($resume !== null) {
            $resume = Checkpoint::resolve($resume);
            [$model, $optimizer, $tokenizer, $saved] = Checkpoint::load($resume, $driver);
            $settings = TrainingConfig::fromArray($saved['settings']);
            $random = new Random($saved['rng_state']);
            $data ??= $saved['data_directory'];
            $expectedHash = $saved['data_manifest_sha256'];
            $initialization = $saved['initialization'] ?? [];
            $supervisedTokens = $saved['supervised_tokens_seen'] ?? $saved['tokens_seen'] ?? 0;
        } else {
            $definition = Json::read($config);
            $training = $definition['training'];
            if ($steps !== null) {
                $training['steps'] = $steps;
            }
            $settings = TrainingConfig::fromArray($training);
            $modelConfig = ModelConfig::fromArray($definition);
            $data ??= 'data/stories-4096';
            if ($initialize !== null) {
                $parent = Checkpoint::resolve($initialize);
                [$model, , $tokenizer, $saved] = Checkpoint::load($parent, $driver, withOptimizer: false);
                if ($model->config->toArray() !== $modelConfig->toArray()) {
                    throw new RuntimeException('Fine-tuning requires the same model dimensions as the parent checkpoint.');
                }
                $initialization = [
                    'checkpoint' => realpath($parent),
                    'checkpoint_sha256' => hash_file('sha256', "$parent/checkpoint.json"),
                    'weights_sha256' => hash_file('sha256', "$parent/weights.f32"),
                    'tokenizer_sha256' => $tokenizer->hash(),
                    'parent_data_manifest_sha256' => $saved['data_manifest_sha256'] ?? null,
                    'optimizer' => 'fresh',
                ];
                $prepared = Json::read("$data/manifest.json");
                if (isset($prepared['excluded_training_manifest_sha256']) && $prepared['excluded_training_manifest_sha256'] !== $initialization['parent_data_manifest_sha256']) {
                    throw new RuntimeException('Evaluation exclusions refer to a different pretraining dataset.');
                }
            } else {
                $model = new Decoder($modelConfig, $driver, seed: $settings->seed);
                $tokenizer = "$data/tokenizer.json" |> file_get_contents(...) |> Tokenizer::fromJson(...);
            }
            $optimizer = new AdamW($model);
            $random = new Random($settings->seed);
        }

        return new Trainer($model, $optimizer, $tokenizer, $settings, $random, $data, $run, $report, $expectedHash, $resume, $initialization, $supervisedTokens);
    }
}
