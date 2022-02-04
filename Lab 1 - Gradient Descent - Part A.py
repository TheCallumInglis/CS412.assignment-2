# The Task
#
# Calculate the value of the function z = -(2x - y + 1)2 after one iteration of gradient ascent with delta = 0.01
#   starting from (0,0).
#
# You need to obtain the gradient analytically so you don’t need to use Theano for this part.
#
# You can do that manually in a file or on paper and insert a photo of your solution into your report. (20%)
##
## # Our Function
## z = -(2x - y + 1) ** 2
## #########################
##
## # x_derivative, e.g. d/dx
## = -d/dx (2x - y + 1) ** 2
##
## = -d/dx  2 . (2x - y + 1) . d/dx (2x - y + 1)
##
## = -2 . (2x - y + 1) . (2 . d/dx(x) + d/dx(-y) + d/dx(1))
##
## = -2 . (2x - y + 1) . 2
##
## = -4 . (2x - y + 1)
##
## = -8x + 4y - 4
## #########################
##
##
## # y_derivative, e.g. d/dy
## = -d/dy = 2 . (2x - y + 1) . d/dy (2x - y + 1)
##
## = -2 . (2x - y + 1) . d/dy (2x - y + 1)
##
## = -2 . (2x - y + 1) . (d/dy(2x) - d/dy(y) + d/dy(1))
##
## = -2 . (2x - y + 1) . -1
##
## = 2 . (2x - y + 1)
## #########################
##
##
## x   = x + x_derivative * delta
##     = 0 + (-8x + 4y - 4) . 0.01
##     = (0 + 0 - 4) . 0.01
##     = -4 . 0.01
##     = 0.04
## #########################
##
##
## y   = y - y_derivative * delta
##     = 0 - (2 . (2x - y + 1)) . 0.01
##     = 2 . (0 - 0 + 1) . 0.01
##     = 2 . 0.01
##     = 0.02
## #########################
##
## # Therefore (0.04, 0.02) after one iteration of gradient ascent with delta 0.01 starting at (0,0)