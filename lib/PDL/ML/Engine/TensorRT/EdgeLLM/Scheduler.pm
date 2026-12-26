package PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use JSON::PP ();
use PDL::ML::Engine::TensorRT::EdgeLLM ();

our $VERSION = '0.016';

# Sorted keys give equal requests equal text, which prompt reuse depends on.
my $JSON = JSON::PP->new->utf8->canonical;

my %CONFIG = map { $_ => 1 } qw(
    engine_dir checkpoint_dir reuse_prompts max_records max_snapshots max_pending max_running cuda_graph scheduling
);
my %BOOLEAN = map { $_ => 1 } qw(
    reuse_prompts cuda_graph apply_chat_template enable_thinking skip_special_tokens
    ignore_eos reuse_prompt parallel_tool_calls
);
my %INTEGER = map { $_ => 1 } qw(max_records max_snapshots max_pending max_running max_tokens top_k seed);
my %NUMBER  = map { $_ => 1 } qw(temperature top_p presence_penalty frequency_penalty repetition_penalty);
my %OPTION  = (
    (map { $_ => 1 } qw(
        messages tools stop reasoning_effort apply_chat_template enable_thinking
        skip_special_tokens ignore_eos reuse_prompt parallel_tool_calls max_tokens top_k seed
    )),
    %NUMBER,
);

sub _encode {
    my ($known, %args) = @_;
    my %out;
    for my $key (keys %args) {
        croak "Unknown option '$key'" if !$known->{$key};
        my $value = $args{$key};
        next if !defined $value;
        $out{$key} = $BOOLEAN{$key} ? ($value ? JSON::PP::true : JSON::PP::false)
            : $INTEGER{$key} ? int $value
            : $NUMBER{$key}  ? 0 + $value
            :                  $value;
    }
    return $JSON->encode(\%out);
}

sub new {
    my ($class, %args) = @_;
    croak 'engine_dir => $dir is required' if !length($args{engine_dir} // '');
    return bless { _ptr => _xs_create(_encode(\%CONFIG, %args)) }, $class;
}

sub submit {
    my ($self, $messages, %opts) = @_;
    $messages = [ { role => 'user', content => $messages } ] if !ref $messages;
    croak 'submit needs a prompt or an arrayref of messages' if ref $messages ne 'ARRAY' || !@{$messages};
    return _xs_submit($self->{_ptr}, _encode(\%OPTION, %opts, messages => $messages));
}

sub next_chunk {
    my ($self, $id, $seconds) = @_;
    my $json = _xs_next($self->{_ptr}, $id, int(1000 * ($seconds // 0)));
    return defined $json ? $JSON->decode($json) : undef;
}

sub generate {
    my ($self, $messages, %opts) = @_;
    my $id = $self->submit($messages, %opts);
    my %result = (text => '', token_ids => []);
    while (1) {
        my $chunk = $self->next_chunk($id, 1) // next;
        $result{text} .= delete $chunk->{text};
        push @{ $result{token_ids} }, @{ delete $chunk->{token_ids} };
        @result{ keys %{$chunk} } = values %{$chunk};
        last if $chunk->{finished};
    }
    croak "Generation failed: $result{error}" if defined $result{error};
    delete $result{finished};
    return \%result;
}

sub cancel {
    my ($self, $id) = @_;
    _xs_cancel($self->{_ptr}, $id);
    return;
}

sub status {
    my ($self) = @_;
    return $JSON->decode(_xs_status($self->{_ptr}));
}

sub DESTROY {
    my ($self) = @_;
    my $ptr = delete $self->{_ptr} or return;
    _xs_free($ptr);
    return;
}

sub CLONE_SKIP { return 1 }

1;

__END__

=head1 NAME

PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler - Run several language model requests at once with TensorRT Edge-LLM

=head1 SYNOPSIS

    use PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler;

    my $llm = PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler->new(
        engine_dir     => '/srv/engines/qwen',
        checkpoint_dir => '/srv/models/qwen',
    );

    my $id = $llm->submit('What is a mutex?', max_tokens => 200);
    while (1) {
        my $chunk = $llm->next_chunk($id, 1) or next;
        print $chunk->{text};
        last if $chunk->{finished};
    }

=head1 DESCRIPTION

Requests are started, streamed, and stopped independently, up to the batch size
that the engine was built with. Further ones wait in a queue. The part of a
prompt that is the same as in an earlier request is not computed again.

Everything runs in this process, on a thread of its own. This needs TensorRT
Edge-LLM 0.12 or later. Do not use an object after C<fork>.

=head1 METHODS

=head2 new

=for ref

Load an engine.

=for usage

    my $llm = PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler->new(engine_dir => $dir, %options);

=over 4

=item C<checkpoint_dir>

The directory of the model that the engine was built from. It is needed if the
engine was built without its weights, as is the default since Edge-LLM 0.12.

=item C<reuse_prompts>

Keep the state of earlier prompts, so that a prompt that begins the same is
answered sooner. On by default. C<max_records> and C<max_snapshots> limit how
much is kept.

A model with recurrent layers, such as Qwen3.5, can only continue from the end
of an earlier prompt or answer. A prompt that is merely similar is computed
again, and so is the next one if the chat template writes earlier answers
differently from how the model wrote them. For such models C<max_snapshots> is
the number of these ends that are kept, by default four for each request that
can run at once.

=item C<max_running>

How many requests may run at once. The default is the batch size that the engine
was built with, which is also the most that is possible. Others wait their turn.

=item C<max_pending>

How many requests may be waiting or running, 64 by default.

=item C<scheduling>

C<auto>, C<mixed>, C<prefillFirst>, or C<singleCohort>: how prompts and answers
share the processor. The default is C<auto>.

=item C<cuda_graph>

Use CUDA graphs, which make writing faster. On by default.

=back

=head2 submit

=for ref

Start a request and return its ID, without waiting for the answer.

=for usage

    my $id = $llm->submit($prompt, %options);
    my $id = $llm->submit(\@messages, tools => \@tools, max_tokens => 1000);

Messages and tools are hashrefs as in the OpenAI chat API. Only text is
supported. The options are C<max_tokens> (1024 by default), C<temperature>,
C<top_p>, C<top_k>, C<seed>, C<stop> (an arrayref of strings),
C<presence_penalty>, C<frequency_penalty>, C<repetition_penalty>,
C<enable_thinking>, C<reasoning_effort>, C<skip_special_tokens>, C<ignore_eos>,
C<parallel_tool_calls>, C<apply_chat_template>, and C<reuse_prompt>.

C<top_k> is 1 by default, so the most likely token is always chosen. Set it to
use C<temperature> and C<top_p>.

Dies with a message that starts with C<Busy:> if too many requests are pending.

=head2 next_chunk

=for ref

Return the next piece of an answer, or undef if there is none yet.

=for usage

    my $chunk = $llm->next_chunk($id);
    my $chunk = $llm->next_chunk($id, $seconds);

Waits for up to C<$seconds>, which is 0 by default. A piece is a hashref with
C<text> and C<token_ids>, and when they are known C<prompt_tokens> and
C<reused_prompt_tokens>. The last piece also has C<finished> and
C<finish_reason>: C<stop>, C<length>, C<cancelled>, or C<error>. With C<error>,
the reason is in C<error>. The ID is not valid after the last piece. Dies if the
ID is not valid.

=head2 generate

=for ref

Run a request and wait for the whole answer.

=for usage

    my $answer = $llm->generate($prompt, %options);
    print $answer->{text};

Takes the arguments of L</submit>. Returns a hashref with the keys that
L</next_chunk> describes. Dies if the request fails.

=head2 cancel

=for ref

Stop a request.

=for usage

    $llm->cancel($id);

The ID is not valid afterwards. Does nothing if the request has finished.

=head2 status

=for ref

Return figures about the queue and prompt reuse.

=for usage

    my $status = $llm->status;

A hashref with C<serving>, C<max_batch_size>, C<queued>, C<running>,
C<completed>, C<cancelled>, C<failed>, C<refused>, and C<reuse>, a hashref about
reused prompts. If C<serving> is false, the engine must be loaded again, and
C<reason> says why.

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
