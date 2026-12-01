package PDL::ML::Engine::TensorRT::EdgeLLM;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use XSLoader;

our $VERSION = '0.011';
XSLoader::load('PDL::ML::Engine::TensorRT::EdgeLLM', $VERSION);

sub new {
  my ($class, %args) = @_;
  croak 'engine_dir => $dir is required' unless defined $args{engine_dir};
  my $ptr = _xs_create($args{engine_dir});
  return bless { _ptr => $ptr, engine_dir => $args{engine_dir} }, $class;
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

1;

__END__

=head1 NAME

PDL::ML::Engine::TensorRT::EdgeLLM - NVIDIA TensorRT-Edge-LLM inference engine for PDL ndarrays

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
