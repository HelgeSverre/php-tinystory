<?php

declare(strict_types=1);

namespace TinyStory\Training;

use RuntimeException;
use TinyStory\Data\TokenDataset;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;

final class Trainer
{
    private bool $stopping = false;

    private mixed $lock = null;

    private mixed $metrics = null;

    private int $lastSnapshotStep = -1;

    private readonly TokenDataset $train;

    private readonly TokenDataset $validation;

    private readonly string $manifestHash;

    private readonly string $sourceHash;

    public function __construct(
        public readonly Decoder $model,
        public readonly AdamW $optimizer,
        public readonly Tokenizer $tokenizer,
        public readonly TrainingConfig $config,
        public readonly Random $random,
        public readonly string $data,
        public readonly string $run,
        private readonly ?\Closure $report = null,
        ?string $expectedManifestHash = null,
        ?string $resumeFrom = null,
    ) {
        if ($tokenizer->size !== $model->config->vocabulary || $optimizer->model !== $model) {
            throw new RuntimeException('Model, optimizer, and tokenizer do not match.');
        }
        $manifestPath = "$data/manifest.json";
        if (! is_file($manifestPath)) {
            throw new RuntimeException('Prepared dataset missing: run data:prepare first.');
        }
        $this->manifestHash = hash_file('sha256', $manifestPath);
        if ($expectedManifestHash !== null && $this->manifestHash !== $expectedManifestHash) {
            throw new RuntimeException('Resume dataset differs from the checkpoint dataset.');
        }
        $manifest = json_decode(file_get_contents($manifestPath), true, flags: JSON_THROW_ON_ERROR);
        if (($manifest['format'] ?? '') !== 'php-tinystory-data-v1' || $manifest['tokenizer_sha256'] !== $tokenizer->hash()) {
            throw new RuntimeException('Dataset tokenizer fingerprint mismatch.');
        }
        foreach (['train', 'validation'] as $split) {
            if (! is_file("$data/$split.bin") || hash_file('sha256', "$data/$split.bin") !== $manifest['splits'][$split]['sha256']) {
                throw new RuntimeException("Dataset integrity check failed: $split");
            }
        }
        $this->train = new TokenDataset("$data/train.bin");
        $this->validation = new TokenDataset("$data/validation.bin");
        $this->sourceHash = self::sourceHash();
        if (! is_dir($run) && ! mkdir($run, 0755, true)) {
            throw new RuntimeException("Cannot create run directory: $run");
        }
        $this->lock = fopen("$run/train.lock", 'c');
        if ($this->lock === false || ! flock($this->lock, LOCK_EX | LOCK_NB)) {
            throw new RuntimeException('Another trainer already holds this run directory.');
        }
        if (is_file("$run/metrics.jsonl") && filesize("$run/metrics.jsonl") > 0) {
            $latest = is_file("$run/latest.json")
                ? json_decode(file_get_contents("$run/latest.json"), true, flags: JSON_THROW_ON_ERROR)['checkpoint']
                : null;
            if ($resumeFrom === null || $latest === null || realpath($resumeFrom) !== realpath($latest)) {
                throw new RuntimeException('Existing run requires its latest checkpoint. Use a new run directory to branch from an older checkpoint.');
            }
            $this->lastSnapshotStep = $optimizer->step;
        }
        $this->metrics = fopen("$run/metrics.jsonl", 'ab');
        if ($this->metrics === false) {
            throw new RuntimeException('Cannot write training metrics.');
        }
    }

    private static function sourceHash(): string
    {
        $root = dirname(__DIR__, 2);
        $files = ["$root/native/tensor.c", "$root/native/tensor.h", "$root/composer.lock"];
        foreach (new \RecursiveIteratorIterator(new \RecursiveDirectoryIterator("$root/src")) as $file) {
            if ($file->isFile() && $file->getExtension() === 'php') {
                $files[] = $file->getPathname();
            }
        }
        sort($files);
        $hash = hash_init('sha256');
        foreach ($files as $file) {
            hash_update($hash, substr($file, strlen($root))."\0");
            hash_update_file($hash, $file);
        }

        return hash_final($hash);
    }

    public function requestStop(): void
    {
        $this->stopping = true;
    }

    private function emit(array $event): void
    {
        $event = ['time' => date(DATE_ATOM), 'step' => $this->optimizer->step] + $event;
        $line = json_encode($event, JSON_THROW_ON_ERROR);
        if (fwrite($this->metrics, $line."\n") !== strlen($line) + 1) {
            throw new RuntimeException('Cannot write metrics.');
        }
        fflush($this->metrics);
        Files::replace("$this->run/status.json", $line."\n");
        $this->report?->__invoke($event);
    }

    public static function validationLoss(Decoder $model, TokenDataset $dataset, int $batch, int $batches): float
    {
        $random = new Random(20261020);
        $sum = 0.0;
        for ($i = 0; $i < $batches; $i++) {
            [$x, $y] = $dataset->batch($random, $batch, $model->config->context);
            $sum += $model->loss($x, $y, $batch, $model->config->context);
        }

        return $sum / $batches;
    }

    private function snapshot(): void
    {
        if ($this->lastSnapshotStep === $this->optimizer->step) {
            return;
        }
        $path = sprintf('%s/checkpoints/step-%07d', $this->run, $this->optimizer->step);
        Checkpoint::save($path, $this->model, $this->optimizer, $this->tokenizer, [
            'settings' => $this->config->toArray(),
            'rng_state' => $this->random->state,
            'data_directory' => realpath($this->data),
            'data_manifest_sha256' => $this->manifestHash,
            'source_sha256' => $this->sourceHash,
            'tokens_seen' => $this->optimizer->step * $this->config->batch * $this->config->accumulation * $this->model->config->context,
        ]);
        Files::replace("$this->run/latest.json", json_encode(['checkpoint' => realpath($path)], JSON_THROW_ON_ERROR)."\n");
        $this->lastSnapshotStep = $this->optimizer->step;
        $this->emit(['event' => 'checkpoint', 'path' => $path]);
    }

    private function evaluate(): void
    {
        $loss = self::validationLoss($this->model, $this->validation, $this->config->batch, $this->config->validationBatches);
        $this->emit(['event' => 'validation', 'loss' => $loss, 'perplexity' => exp($loss)]);
        $sampler = new Sampler($this->model, $this->tokenizer);
        $samples = [];
        foreach ([
            'Lily found a small red box under the tree. Inside the box',
            'Tom wanted to help his friend fix the broken toy. First, he',
        ] as $index => $prompt) {
            $samples[] = ['prompt' => $prompt, 'seed' => 100 + $index, 'completion' => implode('', iterator_to_array($sampler->generate($prompt, 96, seed: 100 + $index)))];
        }
        Files::replace(sprintf('%s/samples-%07d.json', $this->run, $this->optimizer->step), json_encode($samples, JSON_PRETTY_PRINT | JSON_INVALID_UTF8_SUBSTITUTE | JSON_THROW_ON_ERROR)."\n");
    }

    /** stopAfter limits this invocation without changing the saved learning-rate horizon. */
    public function run(int $stopAfter = 0): void
    {
        if ($stopAfter < 0) {
            throw new RuntimeException('stop-after cannot be negative.');
        }
        $end = $stopAfter > 0 ? min($this->config->steps, $this->optimizer->step + $stopAfter) : $this->config->steps;
        $tokensPerStep = $this->config->batch * $this->config->accumulation * $this->model->config->context;
        $this->emit(['event' => 'started', 'pid' => getmypid(), 'backend' => $this->model->backend->kind->value, 'parameters' => $this->model->parameterCount, 'tokens_per_step' => $tokensPerStep, 'target_steps' => $this->config->steps, 'source_sha256' => $this->sourceHash]);
        try {
            if ($this->optimizer->step === 0) {
                $this->evaluate();
                $this->snapshot();
            }
            while ($this->optimizer->step < $end && ! $this->stopping) {
                $start = hrtime(true);
                $this->model->zeroGradients();
                $loss = 0.0;
                for ($micro = 0; $micro < $this->config->accumulation; $micro++) {
                    [$x, $y] = $this->train->batch($this->random, $this->config->batch, $this->model->config->context);
                    $loss += $this->model->loss($x, $y, $this->config->batch, $this->model->config->context, backward: true, gradientScale: 1 / $this->config->accumulation);
                }
                $loss /= $this->config->accumulation;
                if (! is_finite($loss)) {
                    throw new RuntimeException('Non-finite loss; training stopped before update.');
                }
                $rate = $this->config->rate($this->optimizer->step + 1);
                $norm = $this->optimizer->update($rate, $this->config->weightDecay, $this->config->clip);
                $seconds = (hrtime(true) - $start) / 1e9;
                $this->emit(['event' => 'train', 'loss' => $loss, 'learning_rate' => $rate, 'gradient_norm' => $norm, 'seconds' => $seconds, 'tokens_per_second' => $tokensPerStep / $seconds, 'tokens_seen' => $this->optimizer->step * $tokensPerStep, 'memory_mb' => memory_get_peak_usage(true) / 1e6]);
                if ($this->optimizer->step % $this->config->validateEvery === 0) {
                    $this->evaluate();
                }
                if ($this->optimizer->step % $this->config->checkpointEvery === 0) {
                    $this->snapshot();
                }
            }
            if ($this->optimizer->step % $this->config->validateEvery !== 0) {
                $this->evaluate();
            }
            $this->snapshot();
            $this->emit(['event' => $this->optimizer->step >= $this->config->steps ? 'completed' : 'stopped']);
        } catch (\Throwable $error) {
            // A partial accumulation must never be published as a resumable update.
            $this->emit(['event' => 'failed', 'error' => $error->getMessage()]);
            throw $error;
        }
    }

    public function __destruct()
    {
        if (is_resource($this->metrics)) {
            fclose($this->metrics);
        }
        if (is_resource($this->lock)) {
            flock($this->lock, LOCK_UN);
            fclose($this->lock);
        }
    }
}
