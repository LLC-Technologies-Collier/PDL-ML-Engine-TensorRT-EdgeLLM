use strict;
use warnings;
use Test::More;
use_ok('PDL::ML::Engine::TensorRT::EdgeLLM');
my $obj = PDL::ML::Engine::TensorRT::EdgeLLM->new;
isa_ok($obj, 'PDL::ML::Engine::TensorRT::EdgeLLM');
done_testing;
