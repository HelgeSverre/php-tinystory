<?php

declare(strict_types=1);

namespace TinyStory\Console;

use Symfony\Component\Console\Attribute\AsCommand;
use Symfony\Component\Console\Attribute\Option;
use Symfony\Component\Console\Output\OutputInterface;
use TinyStory\Data\Prepare;

#[AsCommand(name: 'data:prepare', description: 'Fit our BPE tokenizer, deduplicate stories, and write token streams.')]
final class PrepareCommand
{
    public function __invoke(
        OutputInterface $output,
        #[Option(description: 'Verified raw corpus directory.')]
        string $raw = 'data/raw',
        #[Option(description: 'New prepared dataset directory.')]
        string $destination = 'data/stories-4096',
        #[Option(description: 'Vocabulary size, including bytes and BOS/EOS.')]
        int $vocabulary = 4096,
        #[Option(description: 'Training stories used to fit BPE.')]
        int $tokenizerStories = 20000,
        #[Option(description: 'Number of unique training stories; 0 uses all.')]
        int $stories = 200000,
    ): int {
        $manifest = Prepare::run($raw, $destination, $vocabulary, $tokenizerStories, $stories, static fn (string $message) => Console::log($output, $message));
        $output->writeln(json_encode($manifest, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR), OutputInterface::OUTPUT_RAW);

        return 0;
    }
}
