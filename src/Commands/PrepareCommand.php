<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\DatasetDefinition;
use TinyStory\Data\Preparation\Options;
use TinyStory\Data\Preparation\PrepareDataset;
use TinyStory\Support\Console;

#[AsCommand(name: 'data:prepare', description: 'Prepare verified text or instruction data with reproducible splits and tokenization.')]
final class PrepareCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Option(description: 'Built-in dataset name or custom JSON source definition.')]
        string $dataset = 'tinystories',
        #[Option(description: 'Verified raw source directory.')]
        string $raw = 'data/raw',
        #[Option(description: 'New prepared dataset directory.')]
        string $destination = 'data/stories-4096',
        #[Option(description: 'Vocabulary including byte fallback and BOS/EOS.')]
        int $vocabulary = 4096,
        #[Option(description: 'Eligible training records used to fit BPE.')]
        int $tokenizerRecords = 20000,
        #[Option(description: 'Unique training records; 0 uses all.')]
        int $records = 200000,
        #[Option(description: 'Reuse this tokenizer.json when fine-tuning.')]
        ?string $tokenizer = null,
        #[Option(description: 'Keep whole examples fitting this context; omit for continuous text windows.')]
        ?int $context = null,
        #[Option(description: 'Train only on completion targets; requires --context.')]
        bool $completionOnly = false,
        #[Option(description: 'Reserve this fraction of official validation answers for a separate test set.')]
        float $testFraction = 0.0,
        #[Option(description: 'Exclude this prepared dataset’s training answers from validation/test.')]
        ?string $excludeTrainingData = null,
    ): int {
        $options = new Options($vocabulary, $tokenizerRecords, $records, $tokenizer, $context, $completionOnly, $testFraction, $excludeTrainingData);
        $manifest = (new PrepareDataset(DatasetDefinition::load($dataset)))->run($raw, $destination, $options, static fn (string $message) => Console::log($output, $message));
        $output->writeln(json_encode($manifest, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR), OutputInterface::OUTPUT_RAW);

        return 0;
    }
}
