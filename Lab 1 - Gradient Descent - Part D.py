# The Task
#
# Using Theano library, obtain the gradient for the function
#           v = x*y* z at the point x = 1, y = 1, z=1.
#
# Print the result and use assert statement (as shown in slide 13 for a case of two input variables) to compare with
#   the result that you obtained for the same function in our “Gradients” lab.
#
# Take the screenshots of your entire code and your output and add them to your report. (20%)
import theano

x = theano.tensor.fscalar()
y = theano.tensor.fscalar()
z = theano.tensor.fscalar()

v = x * y * z

gradient = theano.tensor.grad(v, [x, y, z])
differentiate = theano.function([x, y, z], gradient)

result = differentiate(1, 1, 1)
print (result[0], result[1], result[2])
assert result == [1, 1, 1]