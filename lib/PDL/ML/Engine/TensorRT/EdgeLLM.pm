package PDL::ML::Engine::TensorRT::EdgeLLM;

use 5.016;
use strict;
use warnings;
use Carp         qw(croak);
use File::Spec;
use Scalar::Util qw(blessed);
use PDL::LiteF;
use XSLoader;

our $VERSION = '0.016';
XSLoader::load('PDL::ML::Engine::TensorRT::EdgeLLM', $VERSION);

sub engine_name       { return 'tensorrt_edgellm'; }
sub backend_version   { return $VERSION; }
sub available_devices { return ('cuda'); }
sub device            { return $_[0]->{device} // 'cuda:0'; }

sub load {
  my ($class, $engine_dir, %opts) = @_;
  croak 'Usage: PDL::ML::Engine::TensorRT::EdgeLLM->load($engine_dir, %opts)'
    unless defined $engine_dir && length $engine_dir;
  return $class->new(engine_dir => $engine_dir, %opts);
}

sub new {
  my ($class, %args) = @_;
  croak 'engine_dir => $dir is required' unless defined $args{engine_dir} && length $args{engine_dir};
  my $mm_dir = defined $args{multimodal_dir} ? $args{multimodal_dir} : '';
  my $cuda_g = exists $args{cuda_graph} ? ($args{cuda_graph} ? 1 : 0) : 1;
  my $ptr    = _xs_create($args{engine_dir}, $mm_dir, $cuda_g);
  return bless {
    _ptr       => $ptr,
    engine_dir => $args{engine_dir},
    device     => 'cuda:0',
  }, $class;
}

sub _ids_bytes_to_pdl {
  my ($raw_ids) = @_;
  my $n = int(length($raw_ids) / 4);
  my $ids_pdl = zeroes(long, $n);
  if ($n > 0) {
    ${ $ids_pdl->get_dataref } = $raw_ids;
    $ids_pdl->upd_data;
  }
  return $ids_pdl;
}

sub _normalize_messages {
  my ($input, $system_prompt) = @_;
  my @msgs;
  if (defined $system_prompt && length $system_prompt) {
    push @msgs, { role => 'system', text => $system_prompt };
  }
  if (ref($input) eq 'ARRAY') {
    for my $m (@$input) {
      if (ref($m) eq 'HASH') {
        my $role = $m->{role} // 'user';
        my $text = $m->{text} // '';
        my $img  = $m->{image_path};
        if (!$text && ref($m->{parts}) eq 'ARRAY') {
          for my $p (@{ $m->{parts} }) {
            next unless ref($p) eq 'HASH';
            $text .= $p->{text} if defined $p->{text};
            $img  //= $p->{image_path} if defined $p->{image_path};
          }
        }
        push @msgs, { role => $role, text => $text, (defined $img ? (image_path => $img) : ()) };
      } else {
        push @msgs, { role => 'user', text => '' . $m };
      }
    }
  } else {
    push @msgs, { role => 'user', text => $input };
  }
  return \@msgs;
}

sub generate {
  my ($self, $prompt, %opts) = @_;
  croak 'generate($prompt, %opts) requires a prompt string or message arrayref' unless defined $prompt;
  my $sys_prompt  = defined $opts{system_prompt} ? $opts{system_prompt} : '';
  my $temperature = exists $opts{temperature} ? $opts{temperature} + 0.0 : 0.7;
  my $top_p       = exists $opts{top_p}       ? $opts{top_p} + 0.0       : 0.9;
  my $top_k       = exists $opts{top_k}       ? int($opts{top_k})        : 50;
  my $max_tokens  = exists $opts{max_new_tokens}
    ? int($opts{max_new_tokens})
    : (exists $opts{max_tokens} ? int($opts{max_tokens}) : 128);
  my $chat_tmpl   = exists $opts{apply_chat_template} ? ($opts{apply_chat_template} ? 1 : 0) : 1;

  my ($text, $raw_ids);
  if (ref($prompt) eq 'ARRAY') {
    my $msgs = _normalize_messages($prompt, $sys_prompt);
    ($text, $raw_ids) = _xs_generate_messages(
      $self->{_ptr}, $msgs, $temperature, $top_p, $top_k, $max_tokens, $chat_tmpl,
    );
  } else {
    ($text, $raw_ids) = _xs_generate(
      $self->{_ptr}, $prompt, $sys_prompt, $temperature, $top_p, $top_k, $max_tokens, $chat_tmpl,
    );
  }
  return $text unless wantarray;
  return ($text, _ids_bytes_to_pdl($raw_ids));
}

sub tokenize {
  my ($self, $text, %opts) = @_;
  croak 'tokenize($text) requires a string' unless defined $text;
  my $add_bos = $opts{add_bos} ? 1 : 0;
  my $add_eos = $opts{add_eos} ? 1 : 0;
  my $raw_ids = _xs_tokenize($self->{_ptr}, $text, $add_bos, $add_eos);
  return _ids_bytes_to_pdl($raw_ids);
}

sub decode {
  my ($self, $ids, %opts) = @_;
  croak 'decode($ids) requires a PDL ndarray or arrayref' unless defined $ids;
  my $skip = exists $opts{skip_special_tokens} ? ($opts{skip_special_tokens} ? 1 : 0) : 1;
  my $p = (blessed($ids) && $ids->isa('PDL')) ? $ids : long($ids);
  my $l = long($p)->sever;
  return _xs_decode($self->{_ptr}, ${ $l->get_dataref }, $skip);
}

sub get_embedding {
  my ($self, $text) = @_;
  croak 'get_embedding($text) requires a string' unless defined $text;
  my $raw = _xs_get_embedding($self->{_ptr}, $text);
  my $dim = int(length($raw) / 4);
  my $pdl = zeroes(float, $dim);
  if ($dim > 0) {
    ${ $pdl->get_dataref } = $raw;
    $pdl->upd_data;
  }
  return $pdl;
}

sub get_notify_fd {
  my ($self) = @_;
  return _xs_get_notify_fd($self->{_ptr});
}

sub generate_async {
  my ($self, $prompt, %opts) = @_;
  croak 'generate_async($prompt, %opts) requires a prompt string or message arrayref' unless defined $prompt;
  my $sys_prompt  = defined $opts{system_prompt} ? $opts{system_prompt} : '';
  my $temperature = exists $opts{temperature} ? $opts{temperature} + 0.0 : 0.7;
  my $top_p       = exists $opts{top_p}       ? $opts{top_p} + 0.0       : 0.9;
  my $top_k       = exists $opts{top_k}       ? int($opts{top_k})        : 50;
  my $max_tokens  = exists $opts{max_new_tokens}
    ? int($opts{max_new_tokens})
    : (exists $opts{max_tokens} ? int($opts{max_tokens}) : 128);
  my $chat_tmpl   = exists $opts{apply_chat_template} ? ($opts{apply_chat_template} ? 1 : 0) : 1;
  my $streaming   = $opts{streaming} ? 1 : 0;

  my $msgs = _normalize_messages($prompt, $sys_prompt);
  return _xs_generate_async(
    $self->{_ptr}, $msgs, $temperature, $top_p, $top_k, $max_tokens, $chat_tmpl, $streaming,
  );
}

sub is_job_done {
  my ($self, $job_id) = @_;
  return _xs_is_job_done($self->{_ptr}, int($job_id)) ? 1 : 0;
}

sub poll_tokens {
  my ($self, $job_id) = @_;
  my $raw = _xs_poll_tokens($self->{_ptr}, int($job_id));
  return _ids_bytes_to_pdl($raw);
}

sub collect_job {
  my ($self, $job_id) = @_;
  my ($text, $raw_ids) = _xs_collect_job($self->{_ptr}, int($job_id));
  return $text unless wantarray;
  return ($text, _ids_bytes_to_pdl($raw_ids));
}

sub create_session {
  my ($self, %opts) = @_;
  my $max_tokens  = exists $opts{max_new_tokens} ? int($opts{max_new_tokens}) : 512;
  my $temperature = exists $opts{temperature}    ? $opts{temperature} + 0.0   : 0.7;
  my $top_p       = exists $opts{top_p}          ? $opts{top_p} + 0.0         : 0.9;
  my $top_k       = exists $opts{top_k}          ? int($opts{top_k})          : 50;
  return _xs_create_session($self->{_ptr}, $max_tokens, $temperature, $top_p, $top_k);
}

sub destroy_session {
  my ($self, $session_id) = @_;
  _xs_destroy_session($self->{_ptr}, int($session_id));
  return 1;
}

sub session_push_content {
  my ($self, $session_id, $text, %opts) = @_;
  my $role = $opts{role} // 'user';
  _xs_session_push_content($self->{_ptr}, int($session_id), $role, $text // '');
  return 1;
}

sub session_poll_tokens {
  my ($self, $session_id) = @_;
  my $raw = _xs_session_poll_tokens($self->{_ptr}, int($session_id));
  return _ids_bytes_to_pdl($raw);
}

sub session_is_done {
  my ($self, $session_id) = @_;
  return _xs_session_is_done($self->{_ptr}, int($session_id)) ? 1 : 0;
}

sub release_spare_memory {
  my ($self) = @_;
  return _xs_release_spare_memory(ref($self) ? $self->{_ptr} : 0) == 0 ? 1 : 0;
}

sub _find_exe {
  my ($name, @extra_dirs) = @_;
  my @dirs = grep { defined && length } (
    @extra_dirs,
    (defined $ENV{PERL_LOCAL_LIB_ROOT} ? File::Spec->catdir($ENV{PERL_LOCAL_LIB_ROOT}, 'bin') : undef),
    (defined $ENV{HOME}                ? File::Spec->catdir($ENV{HOME}, 'perl5', 'bin')        : undef),
    split(/:/, ($ENV{PATH} // '')),
  );
  for my $d (@dirs) {
    my $cand = File::Spec->catfile($d, $name);
    return $cand if -x $cand;
  }
  return undef;
}

sub export_onnx {
  my ($class, %opts) = @_;
  my $model_dir  = $opts{model_dir}  // croak 'export_onnx requires model_dir => $dir';
  my $output_dir = $opts{output_dir} // croak 'export_onnx requires output_dir => $dir';
  my $device     = $opts{device}     // 'cuda';
  my $force      = $opts{force}      ? 1 : 0;

  if (!$force && -f File::Spec->catfile($output_dir, 'config.json')) {
    return $output_dir;
  }

  my $script = $opts{script_path} // _find_exe('tensorrt-edgellm-export-llm');
  croak 'tensorrt-edgellm-export-llm not found in PATH or ~/perl5/bin (pass script_path => ...)'
    unless defined $script && -f $script;

  my @cmd;
  if (defined $opts{python_bin}) {
    @cmd = ($opts{python_bin}, $script);
  } else {
    my ($vol, $sdir) = File::Spec->splitpath($script);
    my $co_py = File::Spec->catpath($vol, $sdir, 'python3');
    @cmd = (-x $co_py) ? ($co_py, $script) : ($script);
  }
  push @cmd, '--model_dir', $model_dir, '--output_dir', $output_dir, '--device', $device;
  push @cmd, '--output_hidden_states' if $opts{output_hidden_states};
  push @cmd, '--force'                if $force;

  local $ENV{TORCHDYNAMO_DISABLE} = 1;
  my $rc = system(@cmd);
  croak 'tensorrt-edgellm-export-llm failed (exit status ' . ($rc >> 8) . ')' if $rc != 0;
  return $output_dir;
}

sub build_engine {
  my ($class, %opts) = @_;
  my $onnx_dir   = $opts{onnx_dir}   // croak 'build_engine requires onnx_dir => $dir';
  my $engine_dir = $opts{engine_dir} // croak 'build_engine requires engine_dir => $dir';
  my $max_in     = exists $opts{max_input_len}         ? int($opts{max_input_len})         : 1024;
  my $max_kv     = exists $opts{max_kv_cache_capacity} ? int($opts{max_kv_cache_capacity}) : 4096;
  my $max_batch  = exists $opts{max_batch_size}        ? int($opts{max_batch_size})        : 4;
  my $max_lora   = exists $opts{max_lora_rank}         ? int($opts{max_lora_rank})         : 0;
  my $native_ops = $opts{use_trt_native_ops} ? 1 : 0;

  _xs_build($onnx_dir, $engine_dir, $max_in, $max_kv, $max_batch, $max_lora, $native_ops);
  return $engine_dir;
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

sub CLONE_SKIP { 1 }

1;

__END__

=head1 NAME

PDL::ML::Engine::TensorRT::EdgeLLM - NVIDIA TensorRT-Edge-LLM inference engine for PDL ndarrays

=head1 SYNOPSIS

    use PDL::ML::Engine::TensorRT::EdgeLLM;

    my $class = 'PDL::ML::Engine::TensorRT::EdgeLLM';
    $class->export_onnx(model_dir => $model_dir, output_dir => $onnx_dir);
    $class->build_engine(onnx_dir => $onnx_dir, engine_dir => $engine_dir);

    my $llm = $class->load($engine_dir);
    print scalar $llm->generate('What is a mutex?', max_new_tokens => 200);

=head1 DESCRIPTION

Runs language models with TensorRT Edge-LLM, one request at a time. To run several
at once, or to receive an answer while it is being written, use
L<PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler>.

=head1 METHODS

=head2 load

=for ref

Load an engine directory.

=for usage

    my $llm = PDL::ML::Engine::TensorRT::EdgeLLM->load($engine_dir, %options);

Takes the options of L</new>, and dies in the same cases.

=head2 new

=for ref

Load an engine directory that is given as an option.

=for usage

    my $llm = PDL::ML::Engine::TensorRT::EdgeLLM->new(
        engine_dir     => $dir,
        multimodal_dir => $image_engine_dir,
        cuda_graph     => 1,
    );

C<engine_dir> is required. C<multimodal_dir> is the engine for images, if the
model has one. C<cuda_graph> uses CUDA graphs for decoding, and is on by default.
The engine is loaded onto the current CUDA device. Dies if it cannot be loaded.

=head2 generate

=for ref

Generate an answer and wait for it.

=for usage

    my $text         = $llm->generate($prompt, %options);
    my ($text, $ids) = $llm->generate(\@messages, %options);

The input is a prompt string or an arrayref of messages. A message is a string
from the user, or a hashref with C<role> (C<user> by default), C<text>, and
optionally C<image_path>. Instead of C<text>, it may have C<parts>, an arrayref of
hashrefs with C<text> or C<image_path>. The texts are joined, and only the first
image is used.

Returns the text, and in list context also the token IDs as a C<long> ndarray.
Dies if generation fails.

The options are:

=over 4

=item C<system_prompt>

A system message to put before the others.

=item C<max_new_tokens>

The most tokens to generate, 128 by default. C<max_tokens> means the same.

=item C<temperature>, C<top_p>, C<top_k>

How tokens are sampled. The defaults are 0.7, 0.9, and 50.

=item C<apply_chat_template>

Format the messages with the chat template of the model. On by default.

=back

=head2 tokenize

=for ref

Convert text to token IDs.

=for usage

    my $ids = $llm->tokenize($text, add_bos => 1, add_eos => 1);

Returns a C<long> ndarray with one dimension. C<add_bos> and C<add_eos> add the
tokens for the beginning and end of the text, and are off by default. Dies if the
engine directory has no tokenizer.

=head2 decode

=for ref

Convert token IDs to text.

=for usage

    my $text = $llm->decode($ids, skip_special_tokens => 0);

C<$ids> is an ndarray or an arrayref. Special tokens are left out unless
C<skip_special_tokens> is false.

=head2 get_embedding

=for ref

Return a vector that counts the tokens in a text.

=for usage

    my $vector = $llm->get_embedding($text);

Returns a C<float> ndarray of 256 values. Each one is the number of tokens whose
ID has that remainder when divided by 256, and the vector is scaled to length 1.
This does not come from the model and says nothing about meaning: TensorRT
Edge-LLM does not give access to the hidden states.

=head2 generate_async

=for ref

Start generating an answer on a background thread, and return a job ID.

=for usage

    my $job = $llm->generate_async($prompt, %options);
    my $job = $llm->generate_async(\@messages, streaming => 1, %options);

Takes the arguments of L</generate>. Jobs run one after another. Get the result
with L</collect_job> once L</is_job_done> is true. With C<streaming>, the tokens
can also be read with L</poll_tokens>.

=head2 is_job_done

=for ref

Check whether a job has finished or failed.

=for usage

    if ($llm->is_job_done($job)) { ... }

Returns 1 or 0. It is also 1 for an unknown job, such as one that has been
collected.

=head2 poll_tokens

=for ref

Return the token IDs of a streaming job that have not been read yet.

=for usage

    my $ids = $llm->poll_tokens($job);

Returns a C<long> ndarray. All the tokens become available together, when the job
is done. The ndarray is empty before that, for an unknown job, and for a job that
was started without C<streaming>.

=head2 collect_job

=for ref

Return the result of a finished job and forget the job.

=for usage

    my $text         = $llm->collect_job($job);
    my ($text, $ids) = $llm->collect_job($job);

Returns the same as L</generate>. Dies if the job is unknown, failed, or not done.
A job that is not done is kept, and can be collected later.

=head2 get_notify_fd

=for ref

Return a file descriptor that becomes readable when a job or session turn ends.

=for usage

    my $fd = $llm->get_notify_fd;

Watch it with an event loop such as L<AnyEvent> or L<IO::Async>. For each job or
turn that ends, the ID of the job or session can be read from it as a native C
C<long> (C<l!> in C<unpack>). Reading does not block. The descriptor belongs to
the object, so do not close it. It is -1 if it could not be created.

=head2 create_session

=for ref

Start a conversation and return its ID.

=for usage

    my $session = $llm->create_session(max_new_tokens => 512);

A session remembers its messages and answers. The options are C<max_new_tokens>
for each answer (512 by default), and C<temperature>, C<top_p>, and C<top_k> as for
L</generate>. The chat template is always used.

=head2 session_push_content

=for ref

Add a message to a session and start generating an answer.

=for usage

    $llm->session_push_content($session, $text);
    $llm->session_push_content($session, $text, role => 'system');

C<role> is C<user> by default. Every message starts an answer, whatever its role.
The answer is generated on the background thread. Returns 1. Dies if the session is
unknown.

=head2 session_poll_tokens

=for ref

Return the token IDs of a session that have not been read yet.

=for usage

    my $text = $llm->decode($llm->session_poll_tokens($session));

Returns a C<long> ndarray. The tokens of an answer become available together, when
it is complete. The ndarray is empty if there are none or the session is unknown.

=head2 session_is_done

=for ref

Check whether a session has finished its answer.

=for usage

    if ($llm->session_is_done($session)) { ... }

Returns 1 or 0. It is also 1 if no message has been added, if the session is
unknown, and if generation failed. After a failure there are no tokens, and no
error is reported.

=head2 destroy_session

=for ref

Forget a session.

=for usage

    $llm->destroy_session($session);

Returns 1, even if the session is unknown.

=head2 release_spare_memory

=for ref

Return unused memory to the GPU and the operating system.

=for usage

    $llm->release_spare_memory;
    PDL::ML::Engine::TensorRT::EdgeLLM->release_spare_memory;

Waits for the CUDA stream of the object, if there is one, then trims the default
CUDA memory pool, and with glibc also the heap. Returns 1.

=head2 export_onnx

=for ref

Convert a model to ONNX with the C<tensorrt-edgellm-export-llm> program.

=for usage

    PDL::ML::Engine::TensorRT::EdgeLLM->export_onnx(
        model_dir  => $model_dir,
        output_dir => $onnx_dir,
    );

Returns C<output_dir>. If it already has a F<config.json>, nothing is done unless
C<force> is true. Dies if the program is not found or fails. Other options:

=over 4

=item C<device>

The device to export on, C<cuda> by default.

=item C<output_hidden_states>

Passes C<--output_hidden_states> to the program.

=item C<script_path>

The path of the program. By default it is looked for in F<bin> under
C<PERL_LOCAL_LIB_ROOT>, in F<~/perl5/bin>, and in C<PATH>.

=item C<python_bin>

The Python to run it with. By default this is the C<python3> in the same directory
as the program, and if there is none the program is run directly.

=back

=head2 build_engine

=for ref

Build an engine directory from an exported ONNX directory.

=for usage

    PDL::ML::Engine::TensorRT::EdgeLLM->build_engine(
        onnx_dir              => $onnx_dir,
        engine_dir            => $engine_dir,
        max_input_len         => 1024,
        max_kv_cache_capacity => 4096,
        max_batch_size        => 4,
    );

C<onnx_dir> and C<engine_dir> are required. The values shown for the others are the
defaults. The lengths are in tokens. C<max_lora_rank> is 0 by default.
C<use_trt_native_ops> is off by default, and has no effect if TensorRT Edge-LLM
does not have that setting. Returns C<engine_dir>. Dies if the build fails.

=head2 device

=for ref

Return the name of the device, which is always C<cuda:0>.

=for usage

    my $device = $llm->device;

=head2 available_devices

=for ref

List the kinds of device that can be used.

=for usage

    my @devices = PDL::ML::Engine::TensorRT::EdgeLLM->available_devices;

Always returns C<cuda>. It does not check that there is a GPU.

=head2 engine_name

=for ref

Return the name of this engine, C<tensorrt_edgellm>.

=for usage

    my $name = PDL::ML::Engine::TensorRT::EdgeLLM->engine_name;

=head2 backend_version

=for ref

Return the version of this module.

=for usage

    my $version = PDL::ML::Engine::TensorRT::EdgeLLM->backend_version;

This is not the version of the TensorRT Edge-LLM library.

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=head1 STABILITY NOTICE

This distribution is a Wave 2+ Layer 3b engine outside the Wave 1
L<PDL::ML> ndarray-runner contract. Its API is anticipated to evolve in
a future release to unify with L<PDL::ML>.

=cut
