use strict;
use warnings;
use ExtUtils::MakeMaker;
use ExtUtils::CppGuess;
use Alien::TensorRT::EdgeLLM;
use PDL::Core::Dev;

my $cflags   = Alien::TensorRT::EdgeLLM->cflags // '';
my $libs     = Alien::TensorRT::EdgeLLM->libs   // '-ledgellmCore -lnvinfer -lcudart';
my $guess    = ExtUtils::CppGuess->new;
my %cpp_opts = $guess->makemaker_options;
my $cxx      = $guess->compiler_command || 'g++';
my $cxxflags = ($cpp_opts{CCFLAGS} // '') . ' -std=c++17';

WriteMakefile(
  NAME          => 'PDL::ML::Engine::TensorRT::EdgeLLM',
  DISTNAME      => 'PDL-ML-Engine-TensorRT-EdgeLLM',
  VERSION_FROM  => 'lib/PDL/ML/Engine/TensorRT/EdgeLLM.pm',
  ABSTRACT_FROM => 'lib/PDL/ML/Engine/TensorRT/EdgeLLM.pm',
  AUTHOR        => 'C.J. Collier <cjac@google.com>',
  LICENSE       => 'perl_5',
  CONFIGURE_REQUIRES => { 'Alien::TensorRT::EdgeLLM' => '0.011', 'ExtUtils::CppGuess' => '0.26', 'PDL' => '2.080' },
  PREREQ_PM     => { 'PDL' => '2.080' },
  INC           => '-I. ' . PDL::Core::Dev::PDL_INCLUDE() . ' ' . $cflags,
  LIBS          => [ $libs . ' ' . ($guess->linker_flags || '-lstdc++') ],
  XS            => { 'EdgeLLM.xs' => 'EdgeLLM.c' },
  OBJECT        => 'EdgeLLM$(OBJ_EXT) edgellm_bridge$(OBJ_EXT)',
  clean         => { FILES => '*.o EdgeLLM.c EdgeLLM.bs' },
  META_MERGE    => {
    'meta-spec' => { version => 2 },
    resources   => {
      repository => { type => 'git', url => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT-EdgeLLM.git', web => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT-EdgeLLM' },
      bugtracker => { web => 'https://github.com/PDLPorters/PDL-ML-Engine-TensorRT-EdgeLLM/issues' },
    },
  },
);

package MY;
sub postamble {
  return <<"MAKE";
edgellm_bridge\$(OBJ_EXT): edgellm_bridge.cc edgellm_bridge.h
\t$cxx $cxxflags -O2 -fPIC $cflags -I. -c edgellm_bridge.cc -o edgellm_bridge\$(OBJ_EXT)
MAKE
}
