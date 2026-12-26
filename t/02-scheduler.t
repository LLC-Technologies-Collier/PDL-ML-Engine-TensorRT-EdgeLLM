use strict;
use warnings;
use Test::More;
use PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler;

my $class = 'PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler';

can_ok($class, qw(new submit next_chunk generate cancel status));

ok(!eval { $class->new; 1 }, 'new needs an engine directory');
like($@, qr/engine_dir/, 'and says so');
ok(!eval { $class->new(engine_dir => 'x', bogus => 1); 1 }, 'unknown options are refused');
like($@, qr/Unknown option 'bogus'/, 'and named');

# What is sent to the engine
{
    no warnings 'redefine';
    my $sent;
    local *PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler::_xs_submit = sub { $sent = $_[1]; return 7 };
    my $llm = bless {}, $class;
    is($llm->submit("h\x{e9}llo", max_tokens => '5', enable_thinking => 0, top_k => undef), 7, 'submit returns the ID');
    is($sent, '{"enable_thinking":false,"max_tokens":5,"messages":[{"content":"h' . "\xc3\xa9" . 'llo","role":"user"}]}',
        'a prompt becomes a message, with typed options and sorted keys');
    ok(!eval { $llm->submit([]); 1 }, 'an empty conversation is refused');
}

# With a real engine
SKIP: {
    skip 'set EDGELLM_TEST_ENGINE and EDGELLM_TEST_CHECKPOINT to test with an engine', 1 if !$ENV{EDGELLM_TEST_ENGINE};
    subtest 'live engine' => sub {
        my $llm = $class->new(
            engine_dir => $ENV{EDGELLM_TEST_ENGINE}, checkpoint_dir => $ENV{EDGELLM_TEST_CHECKPOINT},
        );
        like($llm->generate('What is 17 * 23? Answer with the number only.', max_tokens => 20)->{text}, qr/391/, 'answers');

        my @ids = map { $llm->submit("Count from $_ to 30.", max_tokens => 40, ignore_eos => 1) } 1, 11;
        my (%chunks, %turns);
        my $previous = 0;
        while (@ids) {
            for my $id (@ids) {
                my $chunk = $llm->next_chunk($id, 0.01) or next;
                $chunks{$id}++;
                $turns{$id}++ if $previous != $id;
                $previous = $id;
                @ids = grep { $_ != $id } @ids if $chunk->{finished};
            }
        }
        cmp_ok($_, '>', 10, 'the answer came in pieces') for values %chunks;
        if ($llm->status->{max_batch_size} > 1) {
            cmp_ok($_, '>', 3, 'two answers were written at the same time') for values %turns;
        }

        # Models with recurrent layers can only continue from the end of an
        # earlier prompt or answer, so add to a conversation and do not repeat it.
        my $long = join ' ', map { "Item $_ is ready." } 1 .. 200;
        my @chat = ({ role => 'user', content => "$long Read notes.txt." });
        $llm->generate(\@chat, max_tokens => 5);
        push @chat, { role => 'assistant', content => '', tool_calls => [
            { id => 'c1', type => 'function', function => { name => 'read', arguments => '{"path":"notes.txt"}' } },
        ] }, { role => 'tool', tool_call_id => 'c1', content => 'The secret word is heron.' };
        my $next = $llm->generate([ @chat, { role => 'tool', tool_call_id => 'c1', content => 'End of file.' } ], max_tokens => 60);
        like($next->{text}, qr/heron|item/i, 'the tool result was read');
        cmp_ok($next->{reused_prompt_tokens}, '>', 0.8 * $next->{prompt_tokens}, 'most of the prompt was reused');

        my $id = $llm->submit('Write a long story.', max_tokens => 2000, ignore_eos => 1);
        $llm->next_chunk($id, 5);
        $llm->cancel($id);
        ok(!eval { $llm->next_chunk($id); 1 }, 'a cancelled request is forgotten');
        like($llm->generate('Say hello.', max_tokens => 10)->{text}, qr/hello/i, 'and the next one works');

        undef $llm;
        $llm = $class->new(
            engine_dir => $ENV{EDGELLM_TEST_ENGINE}, checkpoint_dir => $ENV{EDGELLM_TEST_CHECKPOINT}, max_running => 1,
        );
        is($llm->status->{max_batch_size}, 1, 'max_running limits how many run at once');
        my ($one, $two) = map { $llm->submit("Count to $_.", max_tokens => 30, ignore_eos => 1) } 20, 40;
        my $early = 0;
        while (1) {
            $early++ if $llm->next_chunk($two);
            my $chunk = $llm->next_chunk($one, 0.01) or next;
            last if $chunk->{finished};
        }
        is($early, 0, 'the second request waits for the first');
        while (1) { my $chunk = $llm->next_chunk($two, 1) or next; last if $chunk->{finished} }
        pass('and then runs');
    };
}

done_testing;
