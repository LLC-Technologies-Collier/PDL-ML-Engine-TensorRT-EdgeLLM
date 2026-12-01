use strict;
use warnings;
use Test::More;

use_ok('PDL::ML::Engine::TensorRT::EdgeLLM');
can_ok('PDL::ML::Engine::TensorRT::EdgeLLM', qw(new generate));

eval { PDL::ML::Engine::TensorRT::EdgeLLM->new() };
like($@, qr/engine|dir|path|required/i, 'new() requires an engine directory');

done_testing;
