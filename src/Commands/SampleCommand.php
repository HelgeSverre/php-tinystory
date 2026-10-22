<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\Argument;
use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Checkpoint;
use TinyStory\Training\Sampler;

#[AsCommand(name: 'sample', description: 'Continue a prompt from a trained checkpoint.')]
final class SampleCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Argument(description: 'Checkpoint or run directory.')]
        string $checkpoint,
        #[Argument(description: 'Text prefix or instruction brief.')]
        string $prompt = 'Once upon a time',
        #[Option(description: 'Tensor implementation.')]
        BackendKind $backend = BackendKind::Native,
        #[Option(description: 'Maximum new tokens.')]
        int $tokens = 128,
        #[Option(description: 'Sampling temperature; 0 selects the highest logit.')]
        float $temperature = 0.8,
        #[Option(description: 'Consider this many highest-scoring tokens.')]
        int $topK = 40,
        #[Option(description: 'Deterministic sampling seed.')]
        int $seed = 42,
        #[Option(description: 'Read the prompt verbatim from this UTF-8 text file.')]
        ?string $promptFile = null,
    ): int {
        if ($promptFile !== null) {
            if (! is_file($promptFile) || ! is_readable($promptFile)) {
                throw new \RuntimeException("Cannot read prompt: $promptFile");
            }
            $prompt = file_get_contents($promptFile);
        }
        [$model, , $tokenizer] = Checkpoint::load(Checkpoint::resolve($checkpoint), $backend->create(), withOptimizer: false);
        $output->write($prompt, options: OutputInterface::OUTPUT_RAW);
        foreach ((new Sampler($model, $tokenizer))->generate($prompt, $tokens, $temperature, $topK, $seed) as $text) {
            $output->write($text, options: OutputInterface::OUTPUT_RAW);
        }
        $output->writeln('');

        return 0;
    }
}
