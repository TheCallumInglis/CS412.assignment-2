# The Task
#
# Using the set of “Theano” slides as guidance obtain the derivative for the function (2x+3)**3 at the point x = 1.
#
# Print the result and use assert statement (as shown in slide 11) to compare with the result you obtained for the same
# function in our Gradients lab.
#
# Take the screenshots of your entire code and your output and add them to your report. (10%)
import theano

x = theano.tensor.fscalar()
z = (2*x + 3) ** 3

derivative = theano.tensor.grad(z, x)
differentiate = theano.function([x], derivative)

print (differentiate(1))
assert differentiate(1) == 150