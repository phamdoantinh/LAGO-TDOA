################################################################################
# Automatically-generated file. Do not edit!
# Toolchain: GNU Tools for STM32 (14.3.rel1)
################################################################################

# Add inputs and outputs from these tool invocations to the build variables 
C_SRCS += \
../Core/Inc/deca_device.c \
../Core/Inc/deca_params_init.c 

OBJS += \
./Core/Inc/deca_device.o \
./Core/Inc/deca_params_init.o 

C_DEPS += \
./Core/Inc/deca_device.d \
./Core/Inc/deca_params_init.d 


# Each subdirectory must supply rules for building sources it contributes
Core/Inc/%.o Core/Inc/%.su Core/Inc/%.cyclo: ../Core/Inc/%.c Core/Inc/subdir.mk
	arm-none-eabi-gcc "$<" -mcpu=cortex-m3 -std=gnu11 -g3 -DDEBUG -DUSE_HAL_DRIVER -DSTM32F103xB -c -I../Core/Inc -I../Drivers/STM32F1xx_HAL_Driver/Inc -I../Drivers/STM32F1xx_HAL_Driver/Inc/Legacy -I../Drivers/CMSIS/Device/ST/STM32F1xx/Include -I../Drivers/CMSIS/Include -O0 -ffunction-sections -fdata-sections -Wall -fstack-usage -fcyclomatic-complexity -MMD -MP -MF"$(@:%.o=%.d)" -MT"$@" --specs=nano.specs -mfloat-abi=soft -mthumb -o "$@"

clean: clean-Core-2f-Inc

clean-Core-2f-Inc:
	-$(RM) ./Core/Inc/deca_device.cyclo ./Core/Inc/deca_device.d ./Core/Inc/deca_device.o ./Core/Inc/deca_device.su ./Core/Inc/deca_params_init.cyclo ./Core/Inc/deca_params_init.d ./Core/Inc/deca_params_init.o ./Core/Inc/deca_params_init.su

.PHONY: clean-Core-2f-Inc

