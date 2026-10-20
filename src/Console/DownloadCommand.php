<?php

declare(strict_types=1);

namespace TinyStory\Console;

use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\Corpus;

#[AsCommand(name: 'data:download', description: 'Download the pinned existing TinyStories corpus and verify SHA-256.')]
final class DownloadCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Option(description: 'Destination for the 2.25 GB source corpus.')]
        string $directory = 'data/raw',
    ): int {
        Corpus::download($directory, static fn (string $message) => Console::log($output, $message));

        return 0;
    }
}
