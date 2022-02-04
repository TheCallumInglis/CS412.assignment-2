# The Task
#
# Using the lecture slides as guidance, implement and run Gradient Ascent to find the maximum of the function
#       v(x, y, z) = -(x + y + z - 1)**2
#   starting from the point (0, 0, 0). Use Delta of 0.1.
#
# Run for 10 steps and obtain the output similar to slide 26. Take the screenshots of your entire code and your output
#   and add them to your report.
#
# Hint: when you initialize vector W representing the variables x,y,x, make sure you use the floats
#   0.0, but not the integer 0! (20%)
import theano
import numpy

startingPoint = numpy.asarray([0.0, 0.0, 0.0])
W = theano.shared(startingPoint, 'W')

delta = 0.1

v = -(W[0] + W[1] + W[2] - 1) ** 2 # W[0] = X, W[1] = Y, and so on
gradients = theano.tensor.grad(v, [W])

# Update weights
W_updated = W + (delta * gradients[0])
list_of_updates = [(W, W_updated)]
f = theano.function([], [W, v], updates=list_of_updates)

for _ in range (10):
    print (f())