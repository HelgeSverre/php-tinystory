<?php

declare(strict_types=1);

namespace TinyStory\Commands;

use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\Corpus;
use TinyStory\Data\DatasetDefinition;
use TinyStory\Support\Console;

#[AsCommand(name: 'data:download', description: 'Download pinned dataset files and verify size and SHA-256.')]
final class DownloadCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Option(description: 'Destination for the 2.25 GB source corpus.')]
        string $directory = 'data/raw',
        #[Option(description: 'Built-in dataset name or custom JSON source definition.')]
        string $dataset = 'tinystories',
    ): int {
        (new Corpus(DatasetDefinition::load($dataset)))->download($directory, static fn (string $message) => Console::log($output, $message));

        return 0;
    }
}
