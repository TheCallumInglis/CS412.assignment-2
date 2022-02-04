# The Task
#
# Using our lecture slides as guidance, train a linear model for our Toy Sentiment Analysis task
# using Theano and obtain the output similar to slide 16 from “Sentiment Analysis”.
#
# Take the screenshots of your entire code and your output and add them to your report. (10%)
import theano
import numpy

texts = numpy.asarray([[1,1], [2,0], [1,0], [0,1], [0,1]])
scores = numpy.asarray([-2,2,0,1,-1])

# Gradients
W = theano.shared(numpy.asarray([0.0, 0.0]), 'W')
predictions = theano.tensor.dot(texts, W)
accuracy = -theano.tensor.sqr(predictions - scores).sum() + 10
gradients = theano.tensor.grad(accuracy, [W])

# Updates
W_updated = W + (0.1 * gradients[0])
updates = [(W, W_updated)]

# Training Function
f = theano.function([], accuracy, updates=updates)
for _ in range (10):
    print(f())